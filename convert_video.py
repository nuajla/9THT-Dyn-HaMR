import subprocess
import sys
from pathlib import Path

# Polna pot do ffmpeg.exe (ker ffmpeg ni v Windows PATH)
FFMPEG_PATH = r"C:\Users\ajlan\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.2-full_build\bin\ffmpeg.exe"


def convert_h264_to_mp4(input_path: Path, output_path: Path, fps: int = 30) -> bool:
    cmd = [
        FFMPEG_PATH,
        "-r", str(fps),
        "-i", str(input_path),
        "-c", "copy",
        str(output_path),
        "-y",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ✗ Napaka pri pretvorbi {input_path.name}:")
        print(result.stderr[-500:])  # zadnjih 500 znakov, da ni preveč izpisa
        return False

    return True


def convert_folder(folder: str, fps: int = 30):
    folder_path = Path(folder)

    if not folder_path.is_dir():
        print(f"Mapa ne obstaja: {folder_path}")
        sys.exit(1)

    h264_files = sorted(folder_path.glob("*.h264"))

    if not h264_files:
        print("V mapi ni najdenih .h264 datotek.")
        return

    output_folder = folder_path / "converted_videos_mp4"
    output_folder.mkdir(exist_ok=True)

    print(f"Najdenih {len(h264_files)} .h264 datotek v mapi: {folder_path}")
    print(f"Pretvorjeni videi bodo shranjeni v: {output_folder}\n")

    converted = 0
    skipped = 0
    failed = 0

    for h264_file in h264_files:
        mp4_file = output_folder / (h264_file.stem + ".mp4")

        if mp4_file.exists():
            print(f"⏭  Preskočeno (že obstaja): {mp4_file.name}")
            skipped += 1
            continue

        print(f"⏳ Pretvarjam: {h264_file.name} -> {mp4_file.name}")
        success = convert_h264_to_mp4(h264_file, mp4_file, fps)

        if success:
            print(f"✓ Uspešno: {mp4_file.name}")
            converted += 1
        else:
            failed += 1

    print("\n--- Povzetek ---")
    print(f"Pretvorjenih: {converted}")
    print(f"Preskočenih (že obstajajo): {skipped}")
    print(f"Neuspešnih: {failed}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uporaba: python convert_folder.py <mapa> [fps]")
        print("Primer: python convert_folder.py ./videi 30")
        sys.exit(1)

    folder_arg = sys.argv[1]
    fps_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 30

    convert_folder(folder_arg, fps_arg)