# Setup Guide

Requirements: Python 3.12 and Git.

## 1. Clone the repository

```
git clone <REPO_URL>
cd <FOLDER NAME>
```

## 2. Create a virtual environment

Windows:

```
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install the libraries

```
pip install -r requirements.txt
```

## Notes

- Activate `.venv` every time before you work.
- Add new libraries to `requirements.txt` with a fixed version.
