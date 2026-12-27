#!/bin/bash
# START THE COURSE. Double-click this file. It opens Chapter 1 in your browser.
# To stop the course: close this window.
# To use a different Python: PYTHON=/path/to/python "./Start the course.command"

cd "$(dirname "$0")/notebooks" || { echo "The folder notebooks was not found."; read -r; exit 1; }

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c "import jupyterlab" 2>/dev/null; then
    echo "JupyterLab was not found. Run this command first: pip install -r requirements.txt"
    echo "Push Enter to close."
    read -r
    exit 1
fi

echo "The course starts. A browser tab opens in some seconds."
echo "Keep this window open while you work. Close it to stop the course."
exec "$PYTHON" -m jupyter lab "Chapter 1 - Prepare the text data.ipynb" ${NO_BROWSER:+--no-browser} ${COURSE_PORT:+--port "$COURSE_PORT"}
