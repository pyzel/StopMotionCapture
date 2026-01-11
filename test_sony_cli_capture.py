# test_sony_cli_capture.py
from pathlib import Path
from sony_cli import SonyRemoteCLI, SonyCLIError

# TODO: change these paths to match your actual SDK build & download folder
REMOTECLI_EXE = r"C:\Users\trist\Downloads\CrSDK\build\Debug\RemoteCli.exe"
DOWNLOAD_DIR  = r"C:\Users\trist\PycharmProjects\StopMotionCapture\sonydownload"

def main():
    print("Starting SonyRemoteCLI test...")
    print(f"  exe_path   = {REMOTECLI_EXE}")
    print(f"  downloaddir= {DOWNLOAD_DIR}")

    cli = SonyRemoteCLI(exe_path=REMOTECLI_EXE, download_dir=DOWNLOAD_DIR)

    try:
        print("Launching RemoteCli.exe and waiting for menu...")
        cli.start()
        print("RemoteCli is up. Taking a picture...")

        img_path: Path = cli.take_picture_and_download()
        print(f"Success! Image downloaded to: {img_path}")

        if img_path.exists():
            print(f"File exists and is {img_path.stat().st_size} bytes.")
        else:
            print("⚠ The reported image path does NOT exist on disk.")

    except SonyCLIError as e:
        print(f"SonyCLIError: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        print("Stopping CLI...")
        cli.stop()
        print("Done.")

if __name__ == "__main__":
    main()
