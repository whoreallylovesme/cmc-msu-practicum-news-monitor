import unittest

from runtime.visualization.dashboard import timeline_figure


class TimelineTests(unittest.TestCase):
    def test_line_connects_empty_periods_without_fabricating_scores(self):
        points = [
            {"date": "2026-01-05", "score": 0.4, "comments": 2, "mentions": 1},
            {"date": "2026-01-19", "score": 0.6, "comments": 3, "mentions": 2},
        ]
        figure = timeline_figure(points, {"min": 0, "max": 1}, bucket="week")
        self.assertTrue(figure.data[0].connectgaps)
        self.assertEqual(list(figure.data[0].y), [0.4, None, 0.6])
        self.assertIn("нет оценок", figure.data[0].hovertext[1])
        self.assertEqual(list(figure.data[1].y), [2, 0, 3])


if __name__ == "__main__":
    unittest.main()
