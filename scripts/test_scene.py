from argparse import ArgumentParser, Namespace
from scene.scene_model import SceneModel

scene_dir = ""  # Saved reconstruction directory containing metadata.json and point_clouds/.
image_dir = ""  # Directory containing the reference images named in metadata.json.
save_dir = ""  # Existing output directory for rendered keyframe images.

if __name__ == "__main__":
    parser = ArgumentParser()
    subparsers = parser.add_subparsers(title="mode", dest="mode", required=True)
    local = subparsers.add_parser("local")
    # local.add_argument("scene_dir")
    local.add_argument('--anchor_overlap', type=float, default=0.3)
    client = subparsers.add_parser("client")
    client.add_argument("--ip", default="localhost")
    client.add_argument("--port", type=int, default=6009)
    server = subparsers.add_parser("server")
    # server.add_argument("scene_dir")
    server.add_argument('--anchor_overlap', type=float, default=0.3)
    server.add_argument("--ip", default="localhost")
    server.add_argument("--port", type=int, default=6009)
    args = parser.parse_args()
    if not all((scene_dir, image_dir, save_dir)):
        parser.error("Set scene_dir, image_dir, and save_dir before running this example.")
    scene_model = SceneModel.from_scene(scene_dir, args, image_dir)

    scene_model.test_keyframes(have_test=False, save_path=save_dir)
