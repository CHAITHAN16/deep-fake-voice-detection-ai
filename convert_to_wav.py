from pathlib import Path

from pydub import AudioSegment


INPUT_FILE = Path("h1data.mpeg")
OUTPUT_FILE = Path("data/real/real1.wav")


def main():
    try:
        if not INPUT_FILE.exists():
            raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        audio = AudioSegment.from_file(INPUT_FILE)
        audio.export(OUTPUT_FILE, format="wav")

        print(f"Conversion successful: {INPUT_FILE} -> {OUTPUT_FILE}")
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
    except Exception as exc:
        print(f"Conversion failed: {exc}")


if __name__ == "__main__":
    main()

