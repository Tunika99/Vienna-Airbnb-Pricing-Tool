"""
Vienna Airbnb — Host Pricing Tool

Interactive companion to the Part 5 scenario analysis in
`Vienna_Airbnb_Complete_Report_EN.ipynb`. A host enters listing details and
gets:
  * a model-based nightly price recommendation (EUR), and
  * the top-3 actionable changes ranked by the model's expected price uplift.

Run:
    streamlit run streamlit_app.py

Requires the artifacts produced by the notebook:
    - price_scenario_model.joblib      (fitted XGBoost pipeline)
    - streamlit_app_metadata.json      (feature metadata, defaults, ranges)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("price_scenario_model.joblib")
META_PATH = Path("streamlit_app_metadata.json")

SCENARIO_LABELS: dict[str, str] = {
    "activate_instant_bookable": "Enable instant booking",
    "activate_host_is_superhost": "Become a Superhost",
    "activate_host_identity_verified": "Verify your host identity",
    "activate_amenity_self_checkin": "Add self check-in / smart lock",
    "activate_amenity_workspace": "Add a dedicated workspace",
    "activate_amenity_long_term_stays": "Allow long-term stays",
    "activate_amenity_tv": "Add a TV",
    "activate_amenity_washer": "Add a washer",
    "activate_amenity_coffee": "Add a coffee maker",
    "activate_amenity_luggage_dropoff": "Allow luggage drop-off",
    "activate_amenity_air_conditioning": "Add air conditioning",
    "activate_amenity_pets_allowed": "Allow pets",
    "activate_amenity_wifi": "Add WiFi to the listing",
    "activate_amenity_kitchen": "Add a kitchen",
    "activate_amenity_heating": "Add heating",
    "activate_amenity_parking": "Add parking",
    "improve_host_response_rate_to_95": "Raise host response rate to 95%+",
    "improve_host_acceptance_rate_to_90": "Raise host acceptance rate to 90%+",
    "set_minimum_nights_to_3": "Increase minimum nights to 3",
}

# Structural amenity: keep in the model row (defaults) but no host checkbox and no scenarios.
_SKIP_SCENARIO_TOGGLES = frozenset({"amenity_balcony_or_patio"})


@st.cache_resource(show_spinner=False)
def load_artifacts() -> tuple[Any, dict]:
    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error(
            "Model artifacts not found. Run the Part 5 cells in "
            "`Vienna_Airbnb_Complete_Report_EN.ipynb` to generate "
            f"`{MODEL_PATH.name}` and `{META_PATH.name}` first."
        )
        st.stop()
    model = joblib.load(MODEL_PATH)
    with META_PATH.open("r", encoding="utf-8") as fp:
        meta = json.load(fp)
    return model, meta


def nearest_property_size_cluster(accommodates: int, mapping: dict[int, float]) -> int:
    if not mapping:
        return 0
    items = [(int(k), float(v)) for k, v in mapping.items()]
    items.sort(key=lambda kv: abs(kv[1] - accommodates))
    return items[0][0]


def build_listing_row(form: dict[str, Any], meta: dict) -> dict[str, Any]:
    """Map the host form into the full feature row expected by the pipeline.

    Non-actionable contextual features that the host cannot reasonably enter
    (lat/lon, review proxies, sentiment proxy) are filled from the dataset
    centroids / medians stored in the metadata file.
    """
    defaults = meta["defaults"]
    centroids = meta["neighbourhood_centroids"]
    cluster_map = {int(k): float(v) for k, v in meta["cluster_to_accommodates_median"].items()}

    row: dict[str, Any] = dict(defaults)

    row["property_type_grouped"] = form["property_type_grouped"]
    row["neighbourhood_cleansed"] = form["neighbourhood_cleansed"]
    row["accommodates"] = form["accommodates"]
    row["bedrooms"] = form["bedrooms"]
    row["beds"] = form["beds"]
    row["bathrooms"] = form["bathrooms"]

    centroid = centroids.get(form["neighbourhood_cleansed"], {})
    row["latitude"] = centroid.get("lat", defaults.get("latitude"))
    row["longitude"] = centroid.get("lon", defaults.get("longitude"))
    row["property_size_cluster"] = nearest_property_size_cluster(form["accommodates"], cluster_map)

    row["host_is_superhost"] = float(form["host_is_superhost"])
    row["host_identity_verified"] = float(form["host_identity_verified"])
    row["host_response_time"] = form["host_response_time"]
    row["host_response_rate"] = float(form["host_response_rate"])
    row["host_acceptance_rate"] = float(form["host_acceptance_rate"])
    row["host_listings_count"] = float(form["host_listings_count"])

    row["instant_bookable"] = float(form["instant_bookable"])
    row["minimum_nights"] = int(form["minimum_nights"])
    row["maximum_nights"] = int(form["maximum_nights"])

    row["number_of_reviews"] = int(form["number_of_reviews"])
    row["number_of_reviews_ltm"] = int(form["number_of_reviews_ltm"])
    row["reviews_per_month"] = float(form["reviews_per_month"])
    row["review_scores_rating"] = float(form["review_scores_rating"])
    row["review_scores_cleanliness"] = float(form["review_scores_cleanliness"])
    row["review_scores_communication"] = float(form["review_scores_communication"])
    row["review_scores_location"] = float(form["review_scores_location"])
    row["reviews_count_from_reviews"] = int(form["number_of_reviews"])
    if form["days_since_last_review"] is None:
        row["days_since_last_review"] = defaults.get("days_since_last_review", 365.0)
    else:
        row["days_since_last_review"] = float(form["days_since_last_review"])

    for amenity in meta["amenity_features"]:
        if amenity in _SKIP_SCENARIO_TOGGLES:
            row[amenity] = float(defaults.get(amenity, row.get(amenity, 0.0)))
            continue
        row[amenity] = float(form[amenity])

    return row


def generate_scenarios(row: dict[str, Any], meta: dict) -> list[tuple[str, dict[str, Any]]]:
    scenarios: list[tuple[str, dict[str, Any]]] = []

    for feat in meta["binary_toggle_features"]:
        if feat in _SKIP_SCENARIO_TOGGLES:
            continue
        if row.get(feat) in (0, 0.0, False):
            new_row = dict(row)
            new_row[feat] = 1.0
            scenarios.append((f"activate_{feat}", new_row))

    for feat, target in (("host_response_rate", 95), ("host_acceptance_rate", 90)):
        cur = row.get(feat)
        try:
            cur_num = float(cur)
        except (TypeError, ValueError):
            cur_num = np.nan
        if np.isfinite(cur_num) and cur_num < target:
            new_row = dict(row)
            new_row[feat] = float(target)
            scenarios.append((f"improve_{feat}_to_{target}", new_row))

    if row.get("minimum_nights") in (1, 2):
        new_row = dict(row)
        new_row["minimum_nights"] = 3
        scenarios.append(("set_minimum_nights_to_3", new_row))

    return scenarios


def _row_to_frame(rows: list[dict[str, Any]], features: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{feat: r.get(feat) for feat in features} for r in rows])


def predict_prices(model, rows: list[dict[str, Any]], features: list[str]) -> np.ndarray:
    if not rows:
        return np.array([], dtype=float)
    return np.asarray(model.predict(_row_to_frame(rows, features)), dtype=float)


def main() -> None:
    st.set_page_config(page_title="Vienna Airbnb — Host Pricing Tool", page_icon=None, layout="wide")
    st.title("Vienna Airbnb — Host Pricing Tool")
    st.caption(
        "Enter your listing details below. The model returns a recommended "
        "nightly price (EUR) and the top-3 actionable changes ranked by the "
        "model's expected price uplift."
    )

    model, meta = load_artifacts()
    features: list[str] = meta["features"]
    defaults: dict[str, Any] = meta["defaults"]
    ranges: dict[str, Any] = meta["ranges"]

    def _num_default(name: str, fallback: float) -> float:
        v = defaults.get(name)
        try:
            return float(v) if v is not None else fallback
        except (TypeError, ValueError):
            return fallback

    with st.form("listing_form"):
        st.subheader("Property")
        c1, c2, c3 = st.columns(3)
        with c1:
            property_type = st.selectbox(
                "Property type",
                options=meta["property_types"],
                index=max(0, meta["property_types"].index(defaults.get("property_type_grouped", meta["property_types"][0])))
                if defaults.get("property_type_grouped") in meta["property_types"]
                else 0,
            )
            neighbourhood = st.selectbox(
                "Neighbourhood (district)",
                options=meta["neighbourhoods"],
                index=max(0, meta["neighbourhoods"].index(defaults.get("neighbourhood_cleansed", meta["neighbourhoods"][0])))
                if defaults.get("neighbourhood_cleansed") in meta["neighbourhoods"]
                else 0,
            )
        with c2:
            accommodates = st.number_input(
                "Accommodates", min_value=1, max_value=20, value=int(_num_default("accommodates", 2)), step=1
            )
            bedrooms = st.number_input(
                "Bedrooms", min_value=0, max_value=15, value=int(_num_default("bedrooms", 1)), step=1
            )
        with c3:
            beds = st.number_input(
                "Beds", min_value=0, max_value=20, value=int(_num_default("beds", 1)), step=1
            )
            bathrooms = st.number_input(
                "Bathrooms", min_value=0.0, max_value=10.0, value=float(_num_default("bathrooms", 1.0)), step=0.5
            )

        st.subheader("Host profile")
        h1, h2, h3 = st.columns(3)
        with h1:
            host_is_superhost = st.checkbox("Superhost", value=bool(_num_default("host_is_superhost", 0.0) >= 0.5))
            host_identity_verified = st.checkbox(
                "Host identity verified", value=bool(_num_default("host_identity_verified", 0.0) >= 0.5)
            )
            instant_bookable = st.checkbox(
                "Instant bookable", value=bool(_num_default("instant_bookable", 0.0) >= 0.5)
            )
        with h2:
            host_response_time = st.selectbox(
                "Host response time",
                options=meta["host_response_times"],
                index=max(0, meta["host_response_times"].index(defaults.get("host_response_time", meta["host_response_times"][0])))
                if defaults.get("host_response_time") in meta["host_response_times"]
                else 0,
            )
            host_response_rate = st.slider(
                "Host response rate (%)", min_value=0, max_value=100, value=int(_num_default("host_response_rate", 90))
            )
            host_acceptance_rate = st.slider(
                "Host acceptance rate (%)", min_value=0, max_value=100, value=int(_num_default("host_acceptance_rate", 85))
            )
        with h3:
            host_listings_count = st.number_input(
                "Other listings you manage",
                min_value=0,
                max_value=500,
                value=int(_num_default("host_listings_count", 1)),
                step=1,
            )
            minimum_nights = st.number_input(
                "Minimum nights", min_value=1, max_value=365, value=int(_num_default("minimum_nights", 2)), step=1
            )
            maximum_nights = st.number_input(
                "Maximum nights",
                min_value=1,
                max_value=10_000,
                value=int(_num_default("maximum_nights", 365)),
                step=1,
            )

        st.subheader("Reviews")
        r1, r2, r3 = st.columns(3)
        with r1:
            number_of_reviews = st.number_input(
                "Total reviews", min_value=0, max_value=10_000, value=int(_num_default("number_of_reviews", 0)), step=1
            )
            number_of_reviews_ltm = st.number_input(
                "Reviews in the last 12 months",
                min_value=0,
                max_value=10_000,
                value=int(_num_default("number_of_reviews_ltm", 0)),
                step=1,
                help="Used to derive the `reviews_per_month` model feature automatically.",
            )
        with r2:
            review_scores_rating = st.slider(
                "Overall review score (0 – 5)",
                min_value=0.0,
                max_value=5.0,
                value=float(_num_default("review_scores_rating", 4.7)),
                step=0.1,
            )
            review_scores_cleanliness = st.slider(
                "Cleanliness (0 – 5)",
                min_value=0.0,
                max_value=5.0,
                value=float(_num_default("review_scores_cleanliness", 4.7)),
                step=0.1,
            )
        with r3:
            review_scores_communication = st.slider(
                "Communication (0 – 5)",
                min_value=0.0,
                max_value=5.0,
                value=float(_num_default("review_scores_communication", 4.8)),
                step=0.1,
            )
            review_scores_location = st.slider(
                "Location (0 – 5)",
                min_value=0.0,
                max_value=5.0,
                value=float(_num_default("review_scores_location", 4.7)),
                step=0.1,
            )

        days_since_last_review = st.number_input(
            "Days since last review (leave 0 if no reviews yet)",
            min_value=0,
            max_value=10_000,
            value=int(_num_default("days_since_last_review", 60)),
            step=1,
        )

        st.subheader("Amenities")
        amenity_cols = st.columns(4)
        amenity_values: dict[str, bool] = {}
        _amenities_form = [a for a in meta["amenity_features"] if a not in _SKIP_SCENARIO_TOGGLES]
        for i, amenity in enumerate(_amenities_form):
            with amenity_cols[i % 4]:
                pretty = amenity.replace("amenity_", "").replace("_", " ").title()
                amenity_values[amenity] = st.checkbox(pretty, value=bool(_num_default(amenity, 0.0) >= 0.5))

        submit = st.form_submit_button("Get price recommendation")

    if not submit:
        st.info("Fill in the form and click **Get price recommendation**.")
        return

    form = {
        "property_type_grouped": property_type,
        "neighbourhood_cleansed": neighbourhood,
        "accommodates": int(accommodates),
        "bedrooms": int(bedrooms),
        "beds": int(beds),
        "bathrooms": float(bathrooms),
        "host_is_superhost": bool(host_is_superhost),
        "host_identity_verified": bool(host_identity_verified),
        "instant_bookable": bool(instant_bookable),
        "host_response_time": host_response_time,
        "host_response_rate": float(host_response_rate),
        "host_acceptance_rate": float(host_acceptance_rate),
        "host_listings_count": int(host_listings_count),
        "minimum_nights": int(minimum_nights),
        "maximum_nights": int(maximum_nights),
        "number_of_reviews": int(number_of_reviews),
        "number_of_reviews_ltm": int(number_of_reviews_ltm),
        "reviews_per_month": float(number_of_reviews_ltm) / 12.0,
        "review_scores_rating": float(review_scores_rating),
        "review_scores_cleanliness": float(review_scores_cleanliness),
        "review_scores_communication": float(review_scores_communication),
        "review_scores_location": float(review_scores_location),
        "days_since_last_review": int(days_since_last_review) if days_since_last_review > 0 else None,
        **amenity_values,
    }

    listing_row = build_listing_row(form, meta)
    base_pred = float(predict_prices(model, [listing_row], features)[0])

    scenarios = generate_scenarios(listing_row, meta)
    scenario_rows = [r for _, r in scenarios]
    scenario_preds = predict_prices(model, scenario_rows, features) if scenarios else np.array([])

    st.subheader("Recommended nightly price")
    st.metric(label="Model price (EUR / night)", value=f"{base_pred:,.0f} €")
    st.caption(
        "Reference: model trained on the cleaned Vienna Airbnb scrape. Tail "
        "listings (>500 €/night) are rare; very high estimates should be "
        "sanity-checked against comparable listings in your district."
    )

    st.subheader("Top-3 actions to raise the predicted price")
    if not scenarios:
        st.success(
            "No actionable improvements detected — your listing already has the "
            "amenities and host metrics that the simulator can toggle."
        )
        return

    deltas = scenario_preds - base_pred
    df_scen = pd.DataFrame(
        {
            "scenario": [name for name, _ in scenarios],
            "action": [SCENARIO_LABELS.get(name, name) for name, _ in scenarios],
            "predicted_price_eur": scenario_preds,
            "delta_eur": deltas,
            "delta_pct": deltas / max(base_pred, 1e-6) * 100.0,
        }
    ).sort_values("delta_eur", ascending=False)

    MEANINGFUL_DELTA_EUR = 0.50
    df_meaningful = df_scen[df_scen["delta_eur"] >= MEANINGFUL_DELTA_EUR]

    if df_meaningful.empty:
        st.warning(
            "The model does not predict a meaningful price uplift from any of "
            "the actionable changes for this listing configuration. The "
            "structural features (capacity, room type, district) explain almost "
            "all of the predicted price; the actionable levers move it by less "
            "than 0.50 €."
        )
        top3 = df_scen.head(3).reset_index(drop=True)
    else:
        top3 = df_meaningful.head(3).reset_index(drop=True)

    cols = st.columns(3)
    for i, (_, r) in enumerate(top3.iterrows()):
        with cols[i]:
            delta_eur = r["delta_eur"]
            delta_pct = r["delta_pct"]
            if abs(delta_eur) < MEANINGFUL_DELTA_EUR:
                delta_str = "≈ 0 € (model sees no meaningful uplift)"
            else:
                delta_str = f"{delta_eur:+.1f} € ({delta_pct:+.1f}%)"
            st.metric(
                label=r["action"],
                value=f"{r['predicted_price_eur']:,.0f} €",
                delta=delta_str,
            )

    with st.expander("All evaluated scenarios"):
        st.dataframe(
            df_scen.assign(
                predicted_price_eur=lambda d: d["predicted_price_eur"].round(1),
                delta_eur=lambda d: d["delta_eur"].round(2),
                delta_pct=lambda d: d["delta_pct"].round(2),
            ),
            width="stretch",
            hide_index=True,
        )

    with st.expander("Why is the predicted uplift sometimes near zero?"):
        st.markdown(
            "The XGBoost model was trained on actual Vienna Airbnb listings, "
            "where features like **host response rate** and **acceptance rate** "
            "are heavily concentrated near 100 %. Because the training data "
            "barely contains low-response-rate listings, the model has very "
            "little signal to associate response rate with price.\n\n"
            "As a result, scenarios such as *Raise host response rate to 95%+* "
            "often show a predicted uplift of **0 €** — not because the lever "
            "is irrelevant in the real world, but because the model considers "
            "structural features (capacity, room type, district) to dominate "
            "price by a wide margin. Permutation importance in Part 4 confirms "
            "this ranking.\n\n"
            "These are **predictive** lifts from the model's perspective, not "
            "causal estimates. A near-zero delta means the model has not learned "
            "a price effect for this lever in the Vienna market — it does **not** "
            "prove the lever has no real-world value."
        )


if __name__ == "__main__":
    main()
