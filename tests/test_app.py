import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_forecast_form_and_backtest_render(self):
        app_path = Path(__file__).resolve().parents[1] / "app.py"
        page = AppTest.from_file(str(app_path)).run()
        self.assertFalse(page.exception)
        self.assertEqual(page.title[0].value, "Bike Rental Demand Forecaster")
        self.assertEqual(len(page.tabs), 2)
        self.assertEqual(len(page.dataframe), 1)
        estimate = page.metric[0].value

        page.number_input[0].set_value(15000)
        submit = next(button for button in page.button if button.label == "Estimate demand")
        submit.click().run()
        self.assertFalse(page.exception)
        self.assertNotEqual(page.metric[0].value, estimate)
        self.assertIn("extrapolation", page.warning[0].value)
