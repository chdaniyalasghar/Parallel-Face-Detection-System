@echo off
REM Parallel Face Detection System — Windows quick run
REM Double-click this file. First run installs the libraries (one time).
if not exist venv (
  echo Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate
pip install -q -r requirements.txt
echo.
echo === 1. Serial (9 images) ===
python sequential.py
echo.
echo === 2. Parallel, 4 workers (9 images) ===
python parallel.py
echo.
echo === 3. Benchmark (90 images, median of 3 runs - takes a few minutes) ===
python create_dataset.py
python performance.py
echo.
echo === 4. Opening the Streamlit dashboard ===
echo Browser mein app khul jayegi. Wahan images upload kar ke
echo Sequential aur Parallel dono chala kar time compare karo.
streamlit run app.py
