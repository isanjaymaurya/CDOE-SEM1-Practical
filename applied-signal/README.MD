# Applied Signal and Image Processing Practicals

This repository contains Python practicals for Applied Signal and Image Processing (Semester 1).

## Project Structure

- `practical-1.py` to `practical-10.py` — practical experiment scripts
- `stock/` — input images used by the scripts
- `requirements.txt` — Python dependencies

## Prerequisites

- Python 3.10+ (recommended)
- Windows PowerShell (or any terminal)

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

## Run a Practical

Use:

```powershell
python .\practical-<number>.py
```

Example:

```powershell
python .\practical-7.py
```

## Notes

- Most scripts display plots/images in a window; close the window to return control to terminal.
- Ensure files in `stock/` are present before running image-based practicals.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
