"""
Generate CCTV-style accident videos in CARLA with fixed cameras.
- Spawns vehicles under Traffic Manager to induce incidents.
- Records frames and logs collision frames in metadata.json.
- Includes live ETA and stores camera transform.

Run:
  python scripts/generate_cctv_videos.py --episodes 20 --out_root data/synth --map Town03 --duration 20 --fps 30
"""

import carla
import random
import time
import json
from pathlib import Path

def set_weather(world, i):
    weathers = [
        carla.WeatherParameters.ClearNoon,
        carla.WeatherParameters.CloudySunset,
        carla.WeatherParameters.WetCloudySunset,
        carla.WeatherParameters.HardRainNoon,
        carla.WeatherParameters.SoftRainSunset,
    ]
    world.set_weather(weathers[i % len(weathers)])

def cleanup(world):
    actors = world.get_actors()
    for a in actors:
        try:
            if a.type_id.startswith(("vehicle.", "walker.", "sensor.")):
                a.destroy()
        except:
            pass

def spawn_vehicles(world, num=50, seed=42):
    random.seed(seed)
    bp_lib = world.get_blueprint_library()
    vehicle_bps = bp_lib.filter('vehicle.*')
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    vehicles = []
    for i in range(min(num, len(spawn_points))):
        bp = random.choice(vehicle_bps)
        bp.set_attribute('role_name', f'auto_{i}')
        v = world.try_spawn_actor(bp, spawn_points[i])
        if v:
            vehicles.append(v)
    return vehicles

def configure_traffic_manager(world, vehicles, seed=42):
    tm = world.get_trafficmanager()
    tm.set_random_device_seed(seed)
    tm.set_synchronous_mode(True)
    tm.set_hybrid_physics_mode(True)
    tm.global_percentage_speed_difference(random.randint(-10, 30))
    tm.global_lane_changing_probability(0.3)
    tm.global_distance_to_leading_vehicle(1.0)
    tm.global_percentage_ignore_lights(25)
    for v in vehicles:
        v.set_autopilot(True, tm.get_port())

def attach_collision_sensors(world, vehicles, callback):
    bp_lib = world.get_blueprint_library()
    col_bp = bp_lib.find('sensor.other.collision')
    sensors = []
    for v in vehicles:
        s = world.spawn_actor(col_bp, carla.Transform(), attach_to=v)
        s.listen(lambda event: callback(event))
        sensors.append(s)
    return sensors

def spawn_fixed_camera(world, location, rotation, width=1280, height=720, fps=30):
    bp_lib = world.get_blueprint_library()
    cam_bp = bp_lib.find('sensor.camera.rgb')
    cam_bp.set_attribute('image_size_x', str(width))
    cam_bp.set_attribute('image_size_y', str(height))
    cam_bp.set_attribute('fov', '60')
    cam_bp.set_attribute('sensor_tick', str(1.0 / fps))
    cam_tf = carla.Transform(location, rotation)
    camera = world.spawn_actor(cam_bp, cam_tf)
    return camera, cam_tf

def generate_episode(client, out_root, episode_idx=0, map_name='Town03', duration_sec=20, fps=30):
    try:
        world = client.load_world(map_name)
    except:
        world = client.get_world()
    cleanup(world)
    world.set_synchronous_mode(True)
    set_weather(world, episode_idx)

    vehicles = spawn_vehicles(world, num=50, seed=episode_idx)
    configure_traffic_manager(world, vehicles, seed=episode_idx)

    cam_loc = carla.Location(x=40, y=-10, z=16)
    cam_rot = carla.Rotation(pitch=-25, yaw=60, roll=0)
    camera, cam_tf = spawn_fixed_camera(world, cam_loc, cam_rot, width=1280, height=720, fps=fps)

    out_dir = Path(out_root) / f"episode_{episode_idx:05d}"
    frames_dir = out_dir / "images"
    frames_dir.mkdir(parents=True, exist_ok=True)

    state = {
        "video_name": f"episode_{episode_idx:05d}",
        "fps": fps,
        "num_frames": 0,
        "anomaly_start": None,
        "anomaly_end": None,
        "collisions": [],
        "camera_transform": {
            "loc": {"x": cam_tf.location.x, "y": cam_tf.location.y, "z": cam_tf.location.z},
            "rot": {"pitch": cam_tf.rotation.pitch, "yaw": cam_tf.rotation.yaw, "roll": cam_tf.rotation.roll}
        }
    }

    def on_collision(event: carla.CollisionEvent):
        frame = world.get_snapshot().frame
        other = event.other_actor
        state["collisions"].append({
            "frame": int(frame),
            "self": event.actor.id,
            "other": other.id,
            "impulse": event.normal_impulse.x ** 2 + event.normal_impulse.y ** 2 + event.normal_impulse.z ** 2
        })
        if state["anomaly_start"] is None:
            state["anomaly_start"] = int(frame)

    collision_sensors = attach_collision_sensors(world, vehicles, on_collision)

    def save_image(image):
        image.save_to_disk(str(frames_dir / f"{image.frame:06d}.jpg"))
    camera.listen(save_image)

    total_ticks = int(duration_sec * fps)
    t0 = time.time()
    for i in range(total_ticks):
        world.tick()
        state["num_frames"] += 1
        if (i+1) % (fps*5) == 0:
            elapsed = time.time() - t0
            tps = (i+1) / elapsed if elapsed > 0 else 0
            remaining = (total_ticks - (i+1)) / tps if tps > 0 else 0
            print(f"[Episode {episode_idx}] {i+1}/{total_ticks} frames | {tps:.1f} tps | ETA {remaining/60:.1f} min")

    camera.stop()
    for s in collision_sensors:
        s.stop()

    if state["collisions"]:
        state["anomaly_end"] = state["collisions"][-1]["frame"]

    meta_path = out_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"[OK] Saved metadata to {meta_path}")

    camera.destroy()
    cleanup(world)
    world.set_synchronous_mode(False)
    return out_dir

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--out_root", default="data/synth")
    ap.add_argument("--map", default="Town03")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(10.0)

    for i in range(args.episodes):
        ep_dir = generate_episode(client, args.out_root, episode_idx=i,
                                  map_name=args.map, duration_sec=args.duration, fps=args.fps)
        print(f"[DONE] Episode {i} → {ep_dir}")