from __future__ import annotations

import json
import os
from typing import Tuple

import gradio as gr
import httpx
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def fetch_model_and_stats() -> Tuple[str, str]:
    try:
        with httpx.Client(timeout=10.0) as client:
            info_resp = client.get(f"{API_BASE_URL}/model/info")
            stats_resp = client.get(f"{API_BASE_URL}/stats")

        if info_resp.status_code == 200:
            info_text = json.dumps(info_resp.json(), indent=2)
        else:
            info_text = f"Error {info_resp.status_code}: {info_resp.text}"

        if stats_resp.status_code == 200:
            stats_text = json.dumps(stats_resp.json(), indent=2)
        else:
            stats_text = f"Error {stats_resp.status_code}: {stats_resp.text}"

        return info_text, stats_text
    except httpx.RequestError as exc:
        msg = f"Failed to reach FastAPI at {API_BASE_URL}: {exc}"
        return msg, msg


def run_prediction(
    med_inc: float,
    house_age: float,
    ave_rooms: float,
    ave_bedrms: float,
    population: float,
    ave_occup: float,
    latitude: float,
    longitude: float,
) -> Tuple[str, str, str]:
    payload = {
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude,
    }
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{API_BASE_URL}/predict", json=payload)

        if resp.status_code == 200:
            data = resp.json()
            pred_usd = data["predicted_median_value"] * 100000.0
            result_md = (
                f"**Predicted Median House Value:** `{data['predicted_median_value']:.4f}` "
                f"(`${pred_usd:,.0f}`)\n\n"
                f"**Model Version:** `{data['model_version']}` | "
                f"**Latency:** `{data['latency_ms']} ms` | "
                f"**Source:** `{data['inference_source']}`"
            )
        elif resp.status_code == 422:
            detail = resp.json().get("detail", resp.text)
            result_md = f"**Validation Error (HTTP 422):**\n```json\n{json.dumps(detail, indent=2)}\n```"
        else:
            result_md = f"**API Error (HTTP {resp.status_code}):** {resp.text}"
    except httpx.RequestError as exc:
        result_md = f"**Connection Error:** Could not reach `{API_BASE_URL}` ({exc})"

    info_text, stats_text = fetch_model_and_stats()
    return result_md, info_text, stats_text


def trigger_reload() -> Tuple[str, str, str]:
    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(f"{API_BASE_URL}/model/reload")

        if resp.status_code == 200:
            data = resp.json()
            status_md = (
                f"**Reload Status:** `{data['status']}` | "
                f"**Previous:** `{data['previous_model_version']}` -> "
                f"**Active:** `{data['new_model_version']}` | "
                f"**At:** `{data['reloaded_at']}`"
            )
        else:
            status_md = f"**Reload Failed (HTTP {resp.status_code}):** {resp.text}"
    except httpx.RequestError as exc:
        status_md = f"**Connection Error:** Could not reach `{API_BASE_URL}` ({exc})"

    info_text, stats_text = fetch_model_and_stats()
    return status_md, info_text, stats_text


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="PropVal Analytics — Valuation Card") as demo:
        gr.Markdown(f"# PropVal Analytics — California Housing Valuation\nConnected to `{API_BASE_URL}`")

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Property Features")
                with gr.Row():
                    med_inc = gr.Number(label="MedInc", value=8.3252)
                    house_age = gr.Number(label="HouseAge", value=41.0)
                with gr.Row():
                    ave_rooms = gr.Number(label="AveRooms", value=6.9841)
                    ave_bedrms = gr.Number(label="AveBedrms", value=1.0238)
                with gr.Row():
                    population = gr.Number(label="Population", value=322.0)
                    ave_occup = gr.Number(label="AveOccup", value=2.5556)
                with gr.Row():
                    latitude = gr.Number(label="Latitude", value=37.88)
                    longitude = gr.Number(label="Longitude", value=-122.23)

                predict_btn = gr.Button("Predict", variant="primary")
                prediction_output = gr.Markdown("Click **Predict** to request a valuation.")

            with gr.Column(scale=1):
                gr.Markdown("### Model & Batch Stats Card")
                model_info_box = gr.Code(label="GET /model/info", language="json")
                stats_box = gr.Code(label="GET /stats", language="json")

                with gr.Row():
                    refresh_btn = gr.Button("Refresh Stats")
                    reload_btn = gr.Button("Reload Champion Model", variant="secondary")

                reload_output = gr.Markdown("")

        predict_btn.click(
            fn=run_prediction,
            inputs=[
                med_inc,
                house_age,
                ave_rooms,
                ave_bedrms,
                population,
                ave_occup,
                latitude,
                longitude,
            ],
            outputs=[prediction_output, model_info_box, stats_box],
        )
        refresh_btn.click(
            fn=fetch_model_and_stats,
            inputs=[],
            outputs=[model_info_box, stats_box],
        )
        reload_btn.click(
            fn=trigger_reload,
            inputs=[],
            outputs=[reload_output, model_info_box, stats_box],
        )
        demo.load(
            fn=fetch_model_and_stats,
            inputs=[],
            outputs=[model_info_box, stats_box],
        )

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860)
