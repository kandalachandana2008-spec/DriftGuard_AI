from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest


class AppPageTests(unittest.TestCase):
    def test_sidebar_pages_render_without_exceptions(self):
        pages = [
            "Home Dashboard",
            "Dataset Upload",
            "Statistical Analysis",
            "Drift Detection",
            "Data Visualization",
            "Feature Risk Ranking",
            "Reports and Recommendations",
            "About Project",
        ]
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(app_path), default_timeout=60).run()
        self.assertFalse(app.exception, "Home Dashboard raised an exception")

        for page in pages[1:]:
            app.sidebar.radio[0].set_value(page)
            app.run()
            self.assertFalse(app.exception, f"{page} raised an exception")
