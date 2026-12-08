"""Streamlit Community Cloud entry point.

The existing deployment is configured to run ``streamlit_app.py``. The app
itself lives in ``app.py``, so this file simply delegates to it and keeps the
old URL working.

Local development can run either file:

    streamlit run app.py
    streamlit run streamlit_app.py
"""

from app import main

main()
