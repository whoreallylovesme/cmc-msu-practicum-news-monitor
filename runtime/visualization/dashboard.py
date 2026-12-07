"""Read-only monitoring dashboard with server-side requests to Web Master."""

import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode, urlsplit

import httpx
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import Response, g, has_request_context, request
from plotly.subplots import make_subplots


ROOT = Path(__file__).resolve().parent
ACCENT = "#9f3919"
PAGE_SIZE = 30
LOGGER = logging.getLogger(__name__)
UNAVAILABLE = "Данные временно недоступны."
LOAD_ERROR = UNAVAILABLE + " Нажмите «Обновить», чтобы повторить."
STALE_ERROR = ("Не удалось обновить данные. Показаны последние успешно загруженные данные. "
               "Нажмите «Обновить», чтобы повторить.")
COMMENTS_ERROR = "Не удалось загрузить комментарии. Нажмите «Найти», чтобы повторить."
HIDDEN = {"display": "none"}


def create_dashboard(master_url, timeout, settings=None):
    settings = settings or {}

    def master(path, params=None):
        try:
            result = httpx.get(
                master_url + (path if path.startswith("/") else "/api/" + path),
                headers={"Authorization": request.headers.get("Authorization", "")},
                params=params, timeout=timeout,
            )
            result.raise_for_status()
            return result.json()
        except (httpx.HTTPError, ValueError) as error:
            LOGGER.exception("Dashboard data request failed")
            raise RuntimeError(UNAVAILABLE) from error

    dashboard = Dash(
        __name__, title="Мониторинг обсуждений", assets_folder=str(ROOT / "assets"),
        update_title="Загрузка…", serve_locally=True,
    )
    dashboard.index_string = dashboard.index_string.replace("<html>", '<html lang="ru">', 1)

    @dashboard.server.before_request
    def authenticate():
        try:
            result = httpx.get(
                master_url + "/api/config",
                headers={"Authorization": request.headers.get("Authorization", "")},
                timeout=timeout,
            )
            if result.status_code == 401:
                return Response("Для просмотра войдите в систему.", status=401,
                                headers={"WWW-Authenticate": result.headers.get("www-authenticate", 'Basic realm="News Monitor"')})
            result.raise_for_status()
            g.monitor_config = result.json()
        except (httpx.HTTPError, ValueError):
            LOGGER.exception("Dashboard authentication request failed")
            return Response(UNAVAILABLE, status=502)

    def layout():
        config = getattr(g, "monitor_config", {}) if has_request_context() else {}
        entity = config.get("monitoring", {}).get("query", "Обсуждения")
        return html.Main([
            dcc.Store(id="report-data"), dcc.Store(id="selection"),
            dcc.Interval(id="refresh", interval=int(settings.get("refresh_seconds", 30)) * 1000),
            html.Header([
                html.P("Операционный мониторинг", className="eyebrow"),
                html.H1(entity, id="entity-title"),
                html.P("Упоминания, настроение и материалы обсуждений", className="subtle"),
            ], className="masthead"),
            html.Div([
                html.Fieldset([
                    html.Legend("Период"),
                    dcc.RadioItems(
                        id="bucket",
                        options=[
                            {"label": html.Span("Неделя"), "value": "week"},
                            {"label": html.Span("День"), "value": "day"},
                        ],
                        value=settings.get("default_bucket", "week"),
                        inline=True, className="period-options", inputClassName="period-input",
                        labelClassName="period-option",
                    ),
                ], className="period-control"),
                html.Div([
                    html.Button("Обновить", id="refresh-now", type="button", className="secondary"),
                    html.A("Скачать отчёт", id="report", download="hn-monitor-report.html",
                           className="button secondary", style=HIDDEN),
                ], className="filter-actions"),
            ], className="filters"),
            html.P("Загрузка данных…", id="notice", role="status", className="notice loading"),
            html.Section([
                html.Div([
                    html.H2("Динамика", id="timeline-heading"),
                    html.Div(id="summary", className="summary"),
                ], className="chart-heading"),
                html.P(id="scale-description", className="subtle"),
                dcc.Loading(dcc.Graph(
                    id="chart", figure=empty_figure("Загрузка данных…"), responsive=True,
                    style={"width": "100%", "minWidth": 0, "height": 430},
                    config={"displaylogo": False, "responsive": True,
                            "toImageButtonOptions": {"filename": "news-monitor"},
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
                ), type="dot", color=ACCENT),
            ], className="panel chart-panel", **{"aria-labelledby": "timeline-heading"}),
            html.Section([
                html.H2("По источникам"),
                html.Div(html.P("Загрузка источников…", className="subtle"), id="source-breakdown"),
            ], className="panel"),
            html.Section([
                html.Div([
                    html.H2("Комментарии"),
                    html.Button("Сбросить период", id="clear-selection", type="button", className="secondary"),
                ], className="section-heading"),
                html.P(id="selected-period", className="subtle"),
                html.Div([
                    html.Div([
                        html.Label("Поиск по комментариям", htmlFor="search"),
                        dcc.Input(id="search", placeholder="Слово или фраза", type="search",
                                  debounce=True, autoComplete="off"),
                    ], className="search-control"),
                    html.Button("Найти", id="find", type="button", className="secondary"),
                ], className="actions", role="search"),
                html.P(id="evidence-caption", className="subtle"),
                html.P("", id="evidence-notice", role="status", className="notice is-hidden"),
                dcc.Loading(html.Div([
                    html.P("Комментарии появятся после загрузки данных.", className="subtle")
                ], id="evidence"), type="dot", color=ACCENT),
                html.Button("Показать ещё", id="load-more", type="button", className="secondary load-more",
                            style=HIDDEN),
            ], className="panel"),
        ], className="layout")

    dashboard.layout = layout

    @dashboard.callback(
        Output("chart", "figure"), Output("summary", "children"), Output("scale-description", "children"),
        Output("report", "href"), Output("report", "style"), Output("report-data", "data"),
        Output("source-breakdown", "children"), Output("notice", "children"), Output("notice", "className"),
        Input("bucket", "value"), Input("refresh", "n_intervals"), Input("refresh-now", "n_clicks"),
        State("report-data", "data"),
    )
    def refresh(bucket, _ticks, _retry, previous):
        try:
            config = g.monitor_config
            entity = config["monitoring"]["query"]
            pipeline = config.get("pipeline", {})
            models = master("/services/ml/models", {"entity": entity})["items"]
            model_id = pipeline.get("model_id")
            if model_id:
                model = next((row for row in models if row["id"] == model_id), None)
                if model is None or model["entity"].casefold() != entity.casefold() or model.get("version") is None:
                    raise RuntimeError(UNAVAILABLE)
            else:
                model = max((row for row in models if row.get("version") is not None),
                            key=lambda row: row.get("updated_at", ""), default=None)
            params = {"entity": entity, "bucket": bucket}
            if model:
                params["model_id"] = model["id"]
            data = master("analytics", params)
            scale = config["score_scale"]
            hint = (f'Шкала {scale["min"]:g}–{scale["max"]:g}. Нажмите на график, чтобы открыть комментарии '
                    "за конкретный период.")
            return (timeline_figure(data["periods"], scale, bucket=bucket), summary(data["summary"]), hint,
                    "/api/report?" + urlencode(params) if model else "",
                    {} if model else HIDDEN,
                    {"entity": entity, "model_id": model["id"] if model else None, "bucket": bucket},
                    source_breakdown(data["sources"]), "", "notice is-hidden")
        except (RuntimeError, KeyError, ValueError):
            if previous:
                return (*[no_update] * 7, STALE_ERROR, "notice error")
            return (empty_figure("Не удалось загрузить данные."),
                    [html.P("Сводка недоступна.", className="subtle")], "", "", HIDDEN, None,
                    html.P("Источники не загружены.", className="subtle"), LOAD_ERROR, "notice error")

    @dashboard.callback(
        Output("evidence", "children"), Output("evidence-caption", "children"),
        Output("selected-period", "children"), Output("selection", "data"),
        Output("evidence-notice", "children"), Output("evidence-notice", "className"),
        Output("load-more", "style"),
        Input("chart", "clickData"), Input("find", "n_clicks"), Input("clear-selection", "n_clicks"),
        Input("load-more", "n_clicks"), Input("search", "n_submit"), Input("report-data", "data"),
        State("search", "value"), State("selection", "data"),
    )
    def evidence(clicked, _find, _clear, _more, _submit, data, query, previous):
        if not data:
            return ([html.P("Комментарии появятся после загрузки данных.", className="subtle")],
                    "", "", None, "", "notice is-hidden", HIDDEN)
        previous_valid = previous and all(previous.get(key) == data.get(key)
                                          for key in ("entity", "model_id", "bucket"))
        if ctx.triggered_id == "report-data" and previous_valid:
            return (no_update,) * 7
        append = ctx.triggered_id == "load-more" and previous_valid
        period = previous.get("period") if previous_valid else None
        search_query = previous.get("query", "") if previous_valid else ""
        if ctx.triggered_id in {"find", "search"}:
            search_query = (query or "").strip()
        if ctx.triggered_id == "clear-selection":
            period = None
        if ctx.triggered_id == "chart" and clicked and clicked.get("points"):
            selected = clicked["points"][0].get("customdata")
            period = selected if isinstance(selected, str) else None
        params = {"entity": data["entity"], "limit": PAGE_SIZE,
                  "offset": len(previous["items"]) if append else 0}
        if data.get("model_id"):
            params["model_id"] = data["model_id"]
        if period:
            first, end = period_bounds(period, data["bucket"])
            params.update(from_date=first.isoformat(), to_date=end.isoformat())
        if search_query:
            params["query"] = search_query
        try:
            result = master("comments", params)
            items = previous["items"] + result["items"] if append else result["items"]
            total = result["total"]
            state = {**data, "period": period, "query": search_query, "items": items, "total": total}
            label = period_label(period, data["bucket"]) if period else "Все периоды"
            return (comments(items, scored=bool(data.get("model_id"))),
                    count_caption({"items": items, "total": total}), label, state,
                    "", "notice is-hidden", {} if len(items) < total else HIDDEN)
        except (RuntimeError, ValueError):
            if previous:
                return no_update, no_update, no_update, no_update, COMMENTS_ERROR, "notice error", no_update
            return ([html.P("Комментарии не загружены.", className="subtle")], "", "", None,
                    COMMENTS_ERROR, "notice error", HIDDEN)

    return dashboard


def period_bounds(value, bucket):
    if bucket not in {"day", "week"}:
        raise ValueError("Unknown period bucket")
    first = date.fromisoformat(value)
    return first, first + timedelta(days=1 if bucket == "day" else 7)


def period_label(value, bucket):
    first, end = period_bounds(value, bucket)
    if bucket == "day":
        return "День: " + first.strftime("%d.%m.%Y")
    return f'Неделя: {first.strftime("%d.%m.%Y")} — {(end - timedelta(days=1)).strftime("%d.%m.%Y")}'


def densify_periods(points, bucket):
    step = timedelta(days=1 if bucket == "day" else 7) if bucket in {"day", "week"} else None
    if step is None:
        raise ValueError("Unknown period bucket")
    if not points:
        return []
    observed = {row["date"]: dict(row) for row in points}
    first = min(date.fromisoformat(value) for value in observed)
    last = max(date.fromisoformat(value) for value in observed)
    result = []
    current = first
    while current <= last:
        value = current.isoformat()
        result.append(observed.get(value, {"date": value, "score": None, "comments": 0, "mentions": 0}))
        current += step
    return result


def empty_figure(message="Пока нет данных для отображения."):
    figure = go.Figure()
    figure.add_annotation(text=message, x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    figure.update_layout(template="plotly_white", height=430, autosize=True,
                         margin=dict(l=35, r=25, t=30, b=35),
                         paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
                         font=dict(family="system-ui", color="#475569", size=14))
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def timeline_figure(points, scale, bucket="week"):
    points = densify_periods(points, bucket)
    if not points:
        return empty_figure("Данных пока нет. Комментарии появятся после сбора и оценки.")
    dates = [row["date"] for row in points]
    labels = [period_label(value, bucket) for value in dates]
    score_hover = [
        label + "<br>Средний балл: " + (f'{row["score"]:.2f}' if row.get("score") is not None else "нет оценок")
        for label, row in zip(labels, points)
    ]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[.72, .28], vertical_spacing=.12)
    figure.add_trace(go.Scatter(
        x=dates, y=[row["score"] for row in points], name="Средний балл", mode="lines+markers",
        customdata=dates, hovertext=score_hover, hovertemplate="%{hovertext}<extra></extra>",
        line=dict(color=ACCENT, width=2.5, shape="linear"), marker=dict(size=6), connectgaps=False,
    ), row=1, col=1)
    figure.add_hline(y=(scale["min"] + scale["max"]) / 2, line_dash="dot", line_color="#94a3b8", row=1, col=1)
    figure.add_trace(go.Bar(
        x=dates, y=[row["comments"] for row in points], name="Комментарии в тредах", customdata=dates,
        hovertext=[f"{label}<br>Комментарии в тредах: {row['comments']}" for label, row in zip(labels, points)],
        hovertemplate="%{hovertext}<extra></extra>", marker_color="#94a3b8",
    ), row=2, col=1)
    figure.add_trace(go.Bar(
        x=dates, y=[row["mentions"] for row in points], name="Упоминания", customdata=dates,
        hovertext=[f"{label}<br>Упоминания: {row['mentions']}" for label, row in zip(labels, points)],
        hovertemplate="%{hovertext}<extra></extra>", marker_color="#475569",
    ), row=2, col=1)
    figure.update_layout(
        template="plotly_white", height=430, margin=dict(l=50, r=20, t=20, b=85),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(family="system-ui", color="#1e293b"),
        autosize=True, barmode="group", showlegend=True,
        legend=dict(orientation="h", yanchor="top", y=-.18, xanchor="center", x=.5, font=dict(size=12)),
        hovermode="x unified", clickmode="event+select", dragmode="zoom",
    )
    figure.update_yaxes(range=[scale["min"], scale["max"]], title_text="Балл", row=1, col=1)
    figure.update_yaxes(title_text="Количество", rangemode="tozero", row=2, col=1)
    figure.update_xaxes(type="date", tickformat="%d.%m.%Y", hoverformat="%d.%m.%Y", nticks=6,
                        gridcolor="#e2e8f0")
    figure.update_yaxes(gridcolor="#e2e8f0", zeroline=False)
    return figure


def summary(values):
    average = f'{values["score"]:.2f}' if values.get("score") is not None else "—"
    return [html.Span([html.Strong(average), " средний балл"]),
            html.Span([html.Strong(str(values["mentions"])), " упоминаний"]),
            html.Span([html.Strong(str(values["comments"])), " комментариев в тредах"]),
            html.Span([html.Strong(str(values["scored"])), " оценено моделью"])]


def source_breakdown(sources):
    if not sources:
        return html.P("Пока нет данных об источниках.", className="subtle")
    rows = []
    for source in sources:
        name = "Hacker News" if source["source"] == "hacker_news" else source["source"]
        score = f'{source["score"]:.2f}' if source.get("score") is not None else "—"
        rows.append(html.Tr([html.Td(name), html.Td(source["comments"]),
                             html.Td(source["mentions"]), html.Td(score)]))
    table = html.Table([
        html.Thead(html.Tr([
            html.Th("Источник", scope="col"), html.Th("Комментарии", scope="col"),
            html.Th("Упоминания", scope="col"), html.Th("Средний балл", scope="col"),
        ])),
        html.Tbody(rows),
    ], className="source-table")
    return html.Div(table, className="table-scroll", tabIndex=0, role="region",
                    **{"aria-label": "Сводка по источникам"})


def count_caption(result):
    return f'Показано {len(result["items"])} из {result["total"]}'


def comments(items, scored=True):
    if not items:
        return [html.P("Комментарии не найдены. Измените период или поисковый запрос.", className="subtle")]
    result = []
    for item in items:
        parsed = urlsplit(item.get("url") or "")
        title = html.Strong(item["story_title"])
        if parsed.scheme in {"https", "http"} and parsed.hostname != "example.invalid":
            title = html.A(item["story_title"], href=item["url"], target="_blank", rel="noopener noreferrer")
        published = datetime.fromisoformat(item["published_at"].replace("Z", "+00:00"))
        source = "Hacker News" if item["source"] == "hacker_news" else item["source"]
        details = [published.strftime("%d.%m.%Y %H:%M UTC"), source]
        if scored:
            details.append(f'Балл {item["score"]:.2f}' if item["score"] is not None else "Мимо темы")
        children = [title, html.P(" · ".join(details), className="metadata"), html.P(item["text"])]
        if item.get("parent_text"):
            children.append(html.Details([html.Summary("Контекст ответа"), html.P(item["parent_text"])]))
        result.append(html.Article(children, className="comment"))
    return result
