import fitz
import tiktoken
import re

from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).parent

RESUME_FOLDER = BASE_DIR / "resumes"

OUTPUT_FOLDER = BASE_DIR / "output"

OUTPUT_FOLDER.mkdir(exist_ok=True)


# Tokenizer
encoding = tiktoken.get_encoding("cl100k_base")


# Clean resume text
def clean_text(text):

    # Remove extra spaces
    text = re.sub(r"[ \t]+", " ", text)

    # Remove repeated blank lines
    text = re.sub(r"\n\s*\n+", "\n", text)

    # Remove standalone page numbers
    text = re.sub(
        r"(?m)^\s*(?:page\s+)?\d+\s*$",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text.strip()


# Read resume
def read_resume(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError("Resume not found")

    extension = path.suffix.lower()

    # Read PDF
    if extension == ".pdf":

        document = fitz.open(path)

        text = ""

        for page in document:
            text += page.get_text() + "\n"

        document.close()

        if not text.strip():
            raise ValueError(
                "No text found. Scanned or empty PDF."
            )

    # Read TXT
    elif extension == ".txt":

        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        if not text.strip():
            raise ValueError("Empty text file")

    else:
        raise ValueError("Unsupported file format")

    # Clean text
    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError("No readable text found")

    # Count characters
    characters = len(cleaned_text)

    # Count tokens
    tokens = len(encoding.encode(cleaned_text))

    return cleaned_text, characters, tokens


# Main function
def main():

    print("=" * 50)
    print("          AI RESUME ANALYZER")
    print("          TASK 1")
    print("=" * 50)

    resume_files = []

    resume_files.extend(RESUME_FOLDER.glob("*.txt"))
    resume_files.extend(RESUME_FOLDER.glob("*.pdf"))

    if not resume_files:

        print("No resume files found!")
        return

    for resume in sorted(resume_files):

        print("\nResume:", resume.name)

        try:

            text, characters, tokens = read_resume(resume)

            print("Status: Success")

            print("Characters:", characters)

            print("Tokens:", tokens)

            print("\nExtracted Text:")

            print(text[:300])

            # Save extracted text
            output_file = (
                OUTPUT_FOLDER / f"{resume.stem}.txt"
            )

            output_file.write_text(
                text,
                encoding="utf-8"
            )

        except Exception as error:

            print("Status: Error")

            print("Message:", error)

        print("-" * 50)


if __name__ == "__main__":
    main()