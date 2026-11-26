import json
import re
import requests
import fitz

from pathlib import Path
from jsonschema import validate


# =================================
# PROJECT PATHS
# =================================

BASE_DIR = Path(__file__).parent

SCHEMA_FILE = BASE_DIR / "schema.json"

PROMPT_FILE = BASE_DIR / "prompts" / "system_prompt.txt"

RESUME_FOLDER = BASE_DIR / "resumes"

OUTPUT_FOLDER = BASE_DIR / "output"

OUTPUT_FOLDER.mkdir(exist_ok=True)


# =================================
# OLLAMA SETTINGS
# =================================

MODEL = "llama3.2"

OLLAMA_URL = "http://localhost:11434/api/chat"


# =================================
# LOAD SCHEMA
# =================================

with open(SCHEMA_FILE, "r", encoding="utf-8") as file:
    schema = json.load(file)


# =================================
# LOAD SYSTEM PROMPT
# =================================

with open(PROMPT_FILE, "r", encoding="utf-8") as file:
    system_prompt = file.read()


# =================================
# READ RESUME
# =================================

def read_resume(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError("Resume not found")

    if path.suffix.lower() == ".txt":

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    elif path.suffix.lower() == ".pdf":

        document = fitz.open(path)

        text = ""

        for page in document:
            text += page.get_text() + "\n"

        document.close()

    else:
        raise ValueError("Only PDF and TXT supported")

    # Clean text
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)

    if not text.strip():
        raise ValueError(
            "No text found. Empty or scanned PDF."
        )

    return text.strip()


# =================================
# EXTRACT RESUME INFORMATION
# =================================

def extract_resume(resume_text):

    payload = {
        "model": MODEL,

        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": resume_text
            }
        ],

        "format": schema,

        "stream": False,

        "options": {
            "temperature": 0
        }
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    result = response.json()

    content = result["message"]["content"]

    data = json.loads(content)

    # Validate JSON output
    validate(
        instance=data,
        schema=schema
    )

    return data


# =================================
# MAIN FUNCTION
# =================================

def main():

    print("=" * 50)
    print("       AI RESUME ANALYZER")
    print("=" * 50)

    resume_files = []

    for extension in ["*.txt", "*.pdf"]:
        resume_files.extend(
            RESUME_FOLDER.glob(extension)
        )

    if not resume_files:
        print("No resume files found!")
        return

    success_count = 0
    error_count = 0

    for resume_file in sorted(resume_files):

        print("\nProcessing:", resume_file.name)

        try:

            # Read resume
            resume_text = read_resume(resume_file)

            print("Resume text extracted successfully")

            # Extract information
            data = extract_resume(resume_text)

            # Save JSON output
            output_file = (
                OUTPUT_FOLDER /
                f"{resume_file.stem}.json"
            )

            with open(
                output_file,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    data,
                    file,
                    indent=4,
                    ensure_ascii=False
                )

            print("Extraction successful!")

            print(json.dumps(data, indent=4))

            success_count += 1

        except Exception as error:

            print("Extraction failed!")
            print("Reason:", error)

            error_count += 1

    # Final report
    print("\n" + "=" * 50)
    print("          FINAL REPORT")
    print("=" * 50)

    print("Total resumes:", len(resume_files))
    print("Successful:", success_count)
    print("Errors:", error_count)

    print("=" * 50)


if __name__ == "__main__":
    main()