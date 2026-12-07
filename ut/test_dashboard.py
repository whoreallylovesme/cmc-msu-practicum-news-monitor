import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from dash import dcc, html, no_update
from flask import g

from runtime.visualization import dashboard as subject


ROOT = Path(__file__).resolve().parents[1]
SCALE = {"min": 0, "max": 1}


def period(day, score, comments=1, mentions=1):
    return {
        "date": day,
        "score": score,
        "comments": comments,
        "mentions": mentions,
        "scored": comments,
        "relevant": mentions,
    }


def component_text(component):
    if component is None:
        return ""
    if isinstance(component, (list, tuple)):
        return " ".join(component_text(item) for item in component)
    if isinstance(component, (str, int, float)):
        return str(component)
    return component_text(getattr(component, "children", None))


def components_by_id(component, result=None):
    result = {} if result is None else result
    if isinstance(component, (list, tuple)):
        for item in component:
            components_by_id(item, result)
    elif not isinstance(component, (str, int, float, type(None))):
        component_id = getattr(component, "id", None)
        if component_id is not None:
            result[component_id] = component
        if hasattr(component, "children"):
            components_by_id(component.children, result)
    return result


def callback_function(app, output_name):
    key = next(key for key in app.callback_map if output_name in key)
    return app.callback_map[key]["callback"].__wrapped__


def comment_item(number):
    return {
        "id": f"c{number}",
        "story_title": f"Discussion {number}",
        "url": "https://example.com/story",
        "published_at": "2026-01-05T12:00:00Z",
        "source": "hacker_news",
        "text": f"Comment {number}",
        "parent_text": "",
        "score": .5,
    }


class DensePeriodTests(unittest.TestCase):
    def test_daily_buckets_are_filled_only_between_observed_bounds(self):
        points = [period("2026-01-04", .75, 3, 2), period("2026-01-01", .25, 2, 1)]

        result = subject.densify_periods(points, "day")

        self.assertEqual([row["date"] for row in result], [
            "2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04",
        ])
        self.assertEqual(result[1], {
            "date": "2026-01-02", "score": None, "comments": 0, "mentions": 0,
        })
        self.assertEqual(result[2]["comments"], 0)
        self.assertEqual(result[2]["mentions"], 0)
        self.assertIsNone(result[2]["score"])
        self.assertEqual(result[0], points[1])
        self.assertEqual(result[-1], points[0])

    def test_weekly_buckets_advance_by_seven_days(self):
        result = subject.densify_periods([
            period("2026-01-05", .25), period("2026-01-19", .75),
        ], "week")

        self.assertEqual([row["date"] for row in result], [
            "2026-01-05", "2026-01-12", "2026-01-19",
        ])
        self.assertIsNone(result[1]["score"])

    def test_bucket_labels_state_full_inclusive_ranges(self):
        self.assertEqual(subject.period_label("2026-01-05", "week"),
                         "Неделя: 05.01.2026 — 11.01.2026")
        self.assertEqual(subject.period_label("2026-01-05", "day"), "День: 05.01.2026")


class TimelineTests(unittest.TestCase):
    def test_missing_periods_have_null_scores_and_do_not_connect_gaps(self):
        figure = subject.timeline_figure([
            period("2026-01-01", .25), period("2026-01-03", .75),
        ], SCALE, bucket="day")
        score = figure.data[0]

        self.assertEqual(list(score.y), [.25, None, .75])
        self.assertIs(score.connectgaps, False)
        self.assertIn("02.01.2026", score.hovertext[1])
        self.assertIn("нет оценок", score.hovertext[1])

    def test_weekly_hover_and_click_data_use_explicit_bucket_ranges(self):
        figure = subject.timeline_figure([period("2026-01-05", .5)], SCALE, bucket="week")

        for trace in figure.data:
            self.assertEqual(trace.customdata[0], "2026-01-05")
            self.assertIn("05.01.2026 — 11.01.2026", trace.hovertext[0])

    def test_key_figure_settings_remain_truthful_and_accessible(self):
        figure = subject.timeline_figure([period("2026-01-05", .5)], SCALE)

        self.assertEqual(tuple(figure.layout.yaxis.range), (0, 1))
        self.assertEqual(figure.layout.xaxis.tickformat, "%d.%m.%Y")
        self.assertEqual(figure.layout.hovermode, "x unified")
        self.assertEqual(figure.layout.paper_bgcolor, "#ffffff")
        self.assertEqual(figure.layout.plot_bgcolor, "#ffffff")
        self.assertEqual(figure.layout.font.family, "system-ui")
        self.assertEqual(figure.layout.shapes[0].y0, .5)
        self.assertEqual(figure.data[0].line.color, subject.ACCENT)


class SummaryTests(unittest.TestCase):
    def test_summary_preserves_totals_and_replaces_duplicate_relevance_count(self):
        values = {"score": None, "comments": 8, "mentions": 3, "relevant": 3, "scored": 6}

        result = subject.summary(values)
        text = component_text(result)

        self.assertIn("—", text)
        self.assertIn("8", text)
        self.assertIn("3", text)
        self.assertIn("6", text)
        self.assertIn("оценено моделью", text)
        self.assertNotIn("оценено по теме", text)
        self.assertEqual(len(result), 4)


class DashboardLayoutTests(unittest.TestCase):
    def setUp(self):
        self.app = subject.create_dashboard("http://unused", 1, {"default_bucket": "week"})
        with self.app.server.test_request_context("/"):
            g.monitor_config = {"monitoring": {"query": "Kubernetes"}}
            self.components = components_by_id(self.app.layout())

    def test_period_uses_visible_native_radios_not_a_dropdown(self):
        bucket = self.components["bucket"]

        self.assertIsInstance(bucket, dcc.RadioItems)
        self.assertEqual([option["value"] for option in bucket.options], ["week", "day"])
        self.assertTrue(bucket.inline)
        self.assertFalse(any(isinstance(item, dcc.Dropdown) for item in self.components.values()))

    def test_entity_comes_from_configuration(self):
        self.assertIsInstance(self.components["entity-title"], html.H1)
        self.assertEqual(self.components["entity-title"].children, "Kubernetes")

    def test_search_enter_refresh_and_more_comments_controls_are_wired(self):
        self.assertTrue(self.components["search"].debounce)
        key = next(key for key in self.app.callback_map if "evidence.children" in key)
        self.assertIn({"id": "search", "property": "n_submit"}, self.app.callback_map[key]["inputs"])
        self.assertEqual(self.components["refresh-now"].children, "Обновить")
        self.assertEqual(self.components["load-more"].children, "Показать ещё")
        self.assertIn('lang="ru"', self.app.index_string)

    def test_initial_chart_has_a_distinct_loading_state(self):
        annotation = self.components["chart"].figure.layout.annotations[0]

        self.assertEqual(annotation.text, "Загрузка данных…")

    def test_legacy_select_overrides_are_removed(self):
        css = (ROOT / "runtime/visualization/assets/dashboard.css").read_text(encoding="utf-8")

        self.assertNotIn(".Select", css)
        self.assertIn("accent-color", css)


class DashboardCallbackTests(unittest.TestCase):
    def setUp(self):
        self.app = subject.create_dashboard("http://unused", 1, {})
        self.data = {"entity": "Kubernetes", "model_id": "m", "bucket": "week"}
        self.addCleanup(setattr, subject.LOGGER, "disabled", subject.LOGGER.disabled)
        subject.LOGGER.disabled = True

    def test_refresh_failure_preserves_last_good_outputs(self):
        callback = callback_function(self.app, "chart.figure")
        previous = dict(self.data)
        with self.app.server.test_request_context("/"), \
                patch.object(subject.httpx, "get", side_effect=httpx.ConnectError("down")):
            g.monitor_config = {
                "monitoring": {"query": "Kubernetes"}, "pipeline": {}, "score_scale": SCALE,
            }
            result = callback("week", 1, 1, previous)

        self.assertTrue(all(value is no_update for value in result[:7]))
        self.assertIn("последние", result[7])
        self.assertIn("Обновить", result[7])
        self.assertEqual(result[8], "notice error")

    def test_initial_refresh_failure_is_not_confused_with_empty_data(self):
        callback = callback_function(self.app, "chart.figure")
        with self.app.server.test_request_context("/"), \
                patch.object(subject.httpx, "get", side_effect=httpx.ConnectError("down")):
            g.monitor_config = {
                "monitoring": {"query": "Kubernetes"}, "pipeline": {}, "score_scale": SCALE,
            }
            result = callback("week", 0, None, None)

        self.assertEqual(result[0].layout.annotations[0].text, "Не удалось загрузить данные.")
        self.assertIn("Обновить", result[7])
        self.assertEqual(result[8], "notice error")

    def test_load_more_requests_the_next_offset_and_appends_results(self):
        callback = callback_function(self.app, "evidence.children")
        previous = {
            **self.data, "period": None, "query": "ingress",
            "items": [comment_item(number) for number in range(30)], "total": 65,
        }
        response = Mock()
        response.json.return_value = {"items": [comment_item(30)], "total": 65}
        with self.app.server.test_request_context("/"), \
                patch.object(subject, "ctx", SimpleNamespace(triggered_id="load-more")), \
                patch.object(subject.httpx, "get", return_value=response) as request:
            result = callback(None, None, None, 1, 0, self.data, "unsubmitted", previous)

        params = request.call_args.kwargs["params"]
        self.assertEqual(params["offset"], 30)
        self.assertEqual(params["limit"], 30)
        self.assertEqual(params["query"], "ingress")
        self.assertEqual(len(result[3]["items"]), 31)
        self.assertEqual(result[1], "Показано 31 из 65")
        self.assertEqual(result[6], {})

    def test_comment_page_failure_keeps_rendered_results_and_shows_error(self):
        callback = callback_function(self.app, "evidence.children")
        previous = {
            **self.data, "period": None, "query": "", "items": [comment_item(1)], "total": 2,
        }
        with self.app.server.test_request_context("/"), \
                patch.object(subject, "ctx", SimpleNamespace(triggered_id="load-more")), \
                patch.object(subject.httpx, "get", side_effect=httpx.ConnectError("down")):
            result = callback(None, None, None, 1, 0, self.data, "", previous)

        self.assertTrue(all(result[index] is no_update for index in (0, 1, 2, 3, 6)))
        self.assertIn("Найти", result[4])
        self.assertEqual(result[5], "notice error")


if __name__ == "__main__":
    unittest.main()
