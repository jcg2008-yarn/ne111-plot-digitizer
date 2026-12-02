import io
import csv
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(
    page_title="NE 111 Plot Digitizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    section[data-testid="stSidebar"] {
        border-right: 1px solid #d5dec8;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #3b4d1e;
    }
    .main-banner {
        background: linear-gradient(90deg, #3b4d1e 0%, #556b2f 100%);
        padding: 1.35rem 1.65rem;
        border-radius: 12px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        border: 1px solid #2d3b16;
    }
    .main-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        color: #ffffff;
        letter-spacing: 0.3px;
    }
    .main-banner p {
        margin: 0.45rem 0 0 0;
        color: #eef3e6;
        font-size: 1rem;
    }
    div[data-testid="stMetric"] {
        background-color: #f7f9f4;
        border: 1px solid #cfd9c1;
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] p {
        color: #4a5d29;
    }
    div[data-testid="stMetricValue"] div {
        color: #263312;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATASET_COLORS = [
    "#c1121f",  # Crimson Red
    "#1d4ed8",  # Royal Blue
    "#3b4d1e",  # Deep Olive
    "#d97706",  # Warm Amber
    "#7c3aed",  # Violet
    "#be185d",  # Magenta
    "#0f766e",  # Deep Teal
]


def setup_session_state():
    """Initialize all variables stored in Streamlit session state."""
    if "image_key" not in st.session_state:
        st.session_state.image_key = None
    if "calib_points" not in st.session_state:
        st.session_state.calib_points = []
    if "current_phase" not in st.session_state:
        st.session_state.current_phase = "calibrate"
    if "datasets" not in st.session_state:
        st.session_state.datasets = [
            {"name": "Dataset 1", "color": DATASET_COLORS[0], "points": []}
        ]
    if "active_idx" not in st.session_state:
        st.session_state.active_idx = 0
    if "last_click" not in st.session_state:
        st.session_state.last_click = None
    if "x_label" not in st.session_state:
        st.session_state.x_label = "x"
    if "y_label" not in st.session_state:
        st.session_state.y_label = "y"
    if "x_scale" not in st.session_state:
        st.session_state.x_scale = "Linear"
    if "y_scale" not in st.session_state:
        st.session_state.y_scale = "Linear"
    if "x0" not in st.session_state:
        st.session_state.x0 = 0.0
    if "y0" not in st.session_state:
        st.session_state.y0 = 0.0
    if "x1" not in st.session_state:
        st.session_state.x1 = 10.0
    if "y2" not in st.session_state:
        st.session_state.y2 = 10.0


def reset_project(new_image_key):
    """Reset calibration and datasets when a new image is uploaded."""
    st.session_state.image_key = new_image_key
    st.session_state.calib_points = []
    st.session_state.current_phase = "calibrate"
    st.session_state.datasets = [
        {"name": "Dataset 1", "color": DATASET_COLORS[0], "points": []}
    ]
    st.session_state.active_idx = 0
    st.session_state.last_click = None


def check_calibration_ready():
    """Verify that 3 non-collinear points and valid axis values are set."""
    if len(st.session_state.calib_points) < 3:
        return False

    p0 = np.array(st.session_state.calib_points[0], dtype=float)
    p1 = np.array(st.session_state.calib_points[1], dtype=float)
    p2 = np.array(st.session_state.calib_points[2], dtype=float)

    u = p1 - p0
    v = p2 - p0

    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) < 1e-6:
        return False

    if st.session_state.x0 == st.session_state.x1:
        return False
    if st.session_state.y0 == st.session_state.y2:
        return False

    if st.session_state.x_scale == "Logarithmic":
        if st.session_state.x0 <= 0 or st.session_state.x1 <= 0:
            return False
    if st.session_state.y_scale == "Logarithmic":
        if st.session_state.y0 <= 0 or st.session_state.y2 <= 0:
            return False

    return True


def convert_pixel_to_data(px, py):
    """Convert clicked image pixel coordinates (px, py) to plot (x, y) values."""
    p0 = np.array(st.session_state.calib_points[0], dtype=float)
    p1 = np.array(st.session_state.calib_points[1], dtype=float)
    p2 = np.array(st.session_state.calib_points[2], dtype=float)

    u = p1 - p0
    v = p2 - p0
    A = np.column_stack((u, v))
    b = np.array([px, py], dtype=float) - p0
    t = np.linalg.solve(A, b)
    tx = t[0]
    ty = t[1]

    if st.session_state.x_scale == "Linear":
        x_val = st.session_state.x0 + tx * (st.session_state.x1 - st.session_state.x0)
    else:
        log_x0 = np.log10(st.session_state.x0)
        log_x1 = np.log10(st.session_state.x1)
        x_val = 10 ** (log_x0 + tx * (log_x1 - log_x0))

    if st.session_state.y_scale == "Linear":
        y_val = st.session_state.y0 + ty * (st.session_state.y2 - st.session_state.y0)
    else:
        log_y0 = np.log10(st.session_state.y0)
        log_y2 = np.log10(st.session_state.y2)
        y_val = 10 ** (log_y0 + ty * (log_y2 - log_y0))

    return float(x_val), float(y_val)


def convert_data_to_pixel(x_val, y_val):
    """Convert edited data values (x_val, y_val) back to image pixels (px, py)."""
    p0 = np.array(st.session_state.calib_points[0], dtype=float)
    p1 = np.array(st.session_state.calib_points[1], dtype=float)
    p2 = np.array(st.session_state.calib_points[2], dtype=float)

    if st.session_state.x_scale == "Linear":
        tx = (x_val - st.session_state.x0) / (st.session_state.x1 - st.session_state.x0)
    else:
        if x_val <= 0:
            return None
        log_x0 = np.log10(st.session_state.x0)
        log_x1 = np.log10(st.session_state.x1)
        tx = (np.log10(x_val) - log_x0) / (log_x1 - log_x0)

    if st.session_state.y_scale == "Linear":
        ty = (y_val - st.session_state.y0) / (st.session_state.y2 - st.session_state.y0)
    else:
        if y_val <= 0:
            return None
        log_y0 = np.log10(st.session_state.y0)
        log_y2 = np.log10(st.session_state.y2)
        ty = (np.log10(y_val) - log_y0) / (log_y2 - log_y0)

    pixel_pos = p0 + tx * (p1 - p0) + ty * (p2 - p0)
    return float(pixel_pos[0]), float(pixel_pos[1])


def update_all_points():
    """Recalculate data coordinates for all stored points if axis settings change."""
    if not check_calibration_ready():
        return
    for ds in st.session_state.datasets:
        for pt in ds["points"]:
            new_x, new_y = convert_pixel_to_data(pt["px"], pt["py"])
            pt["x"] = new_x
            pt["y"] = new_y


def create_csv_text():
    """Format all datasets into the two-row header CSV layout required by the handout."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)

    x_name = st.session_state.x_label.strip()
    if x_name == "":
        x_name = "x"
    y_name = st.session_state.y_label.strip()
    if y_name == "":
        y_name = "y"

    header_row_1 = []
    header_row_2 = []
    for ds in st.session_state.datasets:
        header_row_1.append(ds["name"])
        header_row_1.append("")
        header_row_2.append(x_name)
        header_row_2.append(y_name)

    writer.writerow(header_row_1)
    writer.writerow(header_row_2)

    max_rows = 0
    for ds in st.session_state.datasets:
        if len(ds["points"]) > max_rows:
            max_rows = len(ds["points"])

    for r in range(max_rows):
        data_row = []
        for ds in st.session_state.datasets:
            if r < len(ds["points"]):
                pt = ds["points"][r]
                data_row.append(round(pt["x"], 6))
                data_row.append(round(pt["y"], 6))
            else:
                data_row.append("")
                data_row.append("")
        writer.writerow(data_row)

    return buffer.getvalue()


def draw_annotated_image(img_rgb, disp_w, disp_h):
    """Resize the image and draw calibration crosshairs and dataset points onto it."""
    orig_w, orig_h = img_rgb.size
    sx = disp_w / orig_w
    sy = disp_h / orig_h

    canvas = img_rgb.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(canvas)

    cal_pts = st.session_state.calib_points
    if len(cal_pts) > 0:
        scaled_cal = [(pt[0] * sx, pt[1] * sy) for pt in cal_pts]

        if len(scaled_cal) >= 2:
            draw.line([scaled_cal[0], scaled_cal[1]], fill="#3b4d1e", width=2)
        if len(scaled_cal) >= 3:
            draw.line([scaled_cal[0], scaled_cal[2]], fill="#3b4d1e", width=2)

        labels = ["1:Origin", "2:X-Ref", "3:Y-Ref"]
        for i, (cx, cy) in enumerate(scaled_cal):
            r = 8
            draw.line([(cx - r, cy), (cx + r, cy)], fill="#111827", width=3)
            draw.line([(cx, cy - r), (cx, cy + r)], fill="#111827", width=3)
            draw.ellipse((cx - 4, cy - 4, cx + 4, cy + 4), fill="#facc15", outline="#111827", width=2)
            draw.text((cx + 10, cy - 12), labels[i], fill="#111827")

    for ds in st.session_state.datasets:
        for pt in ds["points"]:
            px = pt["px"] * sx
            py = pt["py"] * sy
            r = 6
            draw.ellipse(
                (px - r, py - r, px + r, py + r),
                fill=ds["color"],
                outline="white",
                width=2,
            )

    return canvas


def main():
    setup_session_state()

    st.markdown(
        """
        <div class="main-banner">
            <h1>NE 111 Plot Digitizer</h1>
            <p>Calibrate axes, extract multiple datasets from linear, log, or tilted plots, and export formatted CSV files.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("1. Upload Plot Image")
        uploaded_file = st.file_uploader(
            "Choose an image (PNG, JPG, GIF, TIFF)",
            type=["png", "jpg", "jpeg", "gif", "tif", "tiff"],
        )

        if uploaded_file is not None:
            key = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.image_key != key:
                reset_project(key)

        st.divider()
        st.subheader("2. Axis Labels & Scales")
        col_a1, col_a2 = st.columns(2)
        with col_a1:
            st.session_state.x_label = st.text_input("X-Axis Name", value=st.session_state.x_label)
            new_x_scale = st.selectbox(
                "X-Axis Scale",
                ["Linear", "Logarithmic"],
                index=0 if st.session_state.x_scale == "Linear" else 1,
            )
        with col_a2:
            st.session_state.y_label = st.text_input("Y-Axis Name", value=st.session_state.y_label)
            new_y_scale = st.selectbox(
                "Y-Axis Scale",
                ["Linear", "Logarithmic"],
                index=0 if st.session_state.y_scale == "Linear" else 1,
            )

        if new_x_scale != st.session_state.x_scale or new_y_scale != st.session_state.y_scale:
            st.session_state.x_scale = new_x_scale
            st.session_state.y_scale = new_y_scale
            update_all_points()

        st.markdown("**Calibration Reference Coordinates**")
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            in_x0 = st.number_input("Origin X0", value=float(st.session_state.x0), format="%.6g")
            in_x1 = st.number_input("X-Ref X1", value=float(st.session_state.x1), format="%.6g")
        with col_c2:
            in_y0 = st.number_input("Origin Y0", value=float(st.session_state.y0), format="%.6g")
            in_y2 = st.number_input("Y-Ref Y2", value=float(st.session_state.y2), format="%.6g")

        if (
            in_x0 != st.session_state.x0
            or in_y0 != st.session_state.y0
            or in_x1 != st.session_state.x1
            or in_y2 != st.session_state.y2
        ):
            st.session_state.x0 = in_x0
            st.session_state.y0 = in_y0
            st.session_state.x1 = in_x1
            st.session_state.y2 = in_y2
            update_all_points()

        st.divider()
        st.subheader("3. Workflow Phase")
        phase_selection = st.radio(
            "Select Active Mode",
            ["Phase 1: Calibrate Axes", "Phase 2: Digitize Points"],
            index=0 if st.session_state.current_phase == "calibrate" else 1,
        )
        if phase_selection.startswith("Phase 1"):
            st.session_state.current_phase = "calibrate"
        else:
            st.session_state.current_phase = "digitize"

        if st.button("Reset Calibration", use_container_width=True):
            st.session_state.calib_points = []
            st.session_state.current_phase = "calibrate"
            st.session_state.last_click = None
            st.rerun()

        st.divider()
        st.subheader("4. Manage Datasets")
        names = [ds["name"] for ds in st.session_state.datasets]
        if st.session_state.active_idx >= len(names):
            st.session_state.active_idx = 0

        chosen_idx = st.selectbox(
            "Active Dataset",
            list(range(len(names))),
            format_func=lambda idx: names[idx],
            index=st.session_state.active_idx,
        )
        st.session_state.active_idx = chosen_idx
        current_ds = st.session_state.datasets[chosen_idx]

        new_ds_name = st.text_input("Dataset Name", value=current_ds["name"])
        if new_ds_name.strip() != "":
            current_ds["name"] = new_ds_name.strip()

        btn1, btn2 = st.columns(2)
        with btn1:
            if st.button("+ New Dataset", use_container_width=True):
                num = len(st.session_state.datasets) + 1
                next_color = DATASET_COLORS[(num - 1) % len(DATASET_COLORS)]
                st.session_state.datasets.append(
                    {"name": f"Dataset {num}", "color": next_color, "points": []}
                )
                st.session_state.active_idx = len(st.session_state.datasets) - 1
                st.rerun()
        with btn2:
            if st.button("Delete Dataset", use_container_width=True):
                if len(st.session_state.datasets) > 1:
                    st.session_state.datasets.pop(chosen_idx)
                    st.session_state.active_idx = 0
                else:
                    st.session_state.datasets[0]["points"] = []
                st.rerun()

        if st.button("Undo Last Point", use_container_width=True):
            if len(current_ds["points"]) > 0:
                current_ds["points"].pop()
                st.session_state.last_click = None
                st.rerun()

    if uploaded_file is None:
        st.info("Upload a plot image in the left sidebar (PNG, JPG, GIF, or TIFF) to get started.")
        return

    raw_image = Image.open(uploaded_file)
    try:
        raw_image.seek(0)
    except Exception:
        pass
    rgb_image = raw_image.convert("RGB")
    orig_w, orig_h = rgb_image.size

    total_pts = 0
    for ds in st.session_state.datasets:
        total_pts += len(ds["points"])

    m1, m2, m3 = st.columns(3)
    cal_status = "Ready (3/3)" if check_calibration_ready() else f"In Progress ({len(st.session_state.calib_points)}/3)"
    m1.metric("Axis Calibration", cal_status)
    m2.metric("Active Dataset", current_ds["name"])
    m3.metric("Total Points Extracted", f"{total_pts} pts ({len(st.session_state.datasets)} datasets)")

    st.write("")

    left_col, right_col = st.columns([1.45, 1.0], gap="large")

    with left_col:
        num_cal = len(st.session_state.calib_points)
        if st.session_state.current_phase == "calibrate":
            if num_cal == 0:
                st.warning("Step 1 of 3: Click the **Origin (X0, Y0)** directly on the graph below.")
            elif num_cal == 1:
                st.warning("Step 2 of 3: Click a known point on the **X-Axis (X1, Y0)**.")
            elif num_cal == 2:
                st.warning("Step 3 of 3: Click a known point on the **Y-Axis (X0, Y2)**.")
            else:
                st.info("All 3 calibration points placed! Switch to **Phase 2: Digitize Points** in the sidebar.")
        else:
            if check_calibration_ready():
                st.success(f"Click directly on the curve to add points to **{current_ds['name']}**.")
            else:
                st.error("Please complete valid 3-point calibration first (and ensure positive values for Log axes).")

        zoom_level = st.slider("Image Zoom (%)", min_value=50, max_value=200, value=120, step=10)
        disp_w = int(680 * (zoom_level / 100.0))
        disp_h = max(250, int(disp_w * (orig_h / orig_w)))

        annotated_img = draw_annotated_image(rgb_image, disp_w, disp_h)
        coords = streamlit_image_coordinates(
            annotated_img,
            key=f"img_click_{st.session_state.image_key}_{disp_w}",
        )

        if coords is not None:
            click_id = [coords["x"], coords["y"]]
            if click_id != st.session_state.last_click:
                st.session_state.last_click = click_id
                px_orig = coords["x"] * (orig_w / disp_w)
                py_orig = coords["y"] * (orig_h / disp_h)

                if st.session_state.current_phase == "calibrate":
                    if len(st.session_state.calib_points) < 3:
                        st.session_state.calib_points.append([px_orig, py_orig])
                        if len(st.session_state.calib_points) == 3 and check_calibration_ready():
                            st.session_state.current_phase = "digitize"
                            update_all_points()
                        st.rerun()
                else:
                    if check_calibration_ready():
                        x_val, y_val = convert_pixel_to_data(px_orig, py_orig)
                        current_ds["points"].append(
                            {"px": px_orig, "py": py_orig, "x": x_val, "y": y_val}
                        )
                        st.rerun()

    with right_col:
        legend_parts = []
        for ds in st.session_state.datasets:
            legend_parts.append(f"<span style='color:{ds['color']}; font-weight:bold;'>● {ds['name']}</span>")
        st.markdown(" &nbsp;&nbsp; ".join(legend_parts), unsafe_allow_html=True)

        tab_edit, tab_export = st.tabs(["Live Data Table", "Export CSV"])

        with tab_edit:
            st.caption(f"Editing **{current_ds['name']}** below automatically updates the markers on the plot.")
            col_x = st.session_state.x_label.strip() if st.session_state.x_label.strip() != "" else "x"
            col_y = st.session_state.y_label.strip() if st.session_state.y_label.strip() != "" else "y"

            rows_list = []
            for pt in current_ds["points"]:
                rows_list.append({col_x: pt["x"], col_y: pt["y"]})

            if len(rows_list) > 0:
                df_points = pd.DataFrame(rows_list)
            else:
                df_points = pd.DataFrame(columns=[col_x, col_y])

            edited_table = st.data_editor(
                df_points,
                num_rows="dynamic",
                use_container_width=True,
                key=f"table_{st.session_state.active_idx}_{len(current_ds['points'])}",
            )

            if check_calibration_ready():
                updated_points = []
                was_modified = len(edited_table) != len(current_ds["points"])

                for idx, row in edited_table.iterrows():
                    try:
                        xv = float(row[col_x])
                        yv = float(row[col_y])
                    except (ValueError, TypeError):
                        continue

                    if np.isnan(xv) or np.isnan(yv):
                        continue

                    if idx < len(current_ds["points"]):
                        prev_pt = current_ds["points"][idx]
                        if np.isclose(xv, prev_pt["x"], rtol=1e-7, atol=1e-9) and np.isclose(
                            yv, prev_pt["y"], rtol=1e-7, atol=1e-9
                        ):
                            updated_points.append(prev_pt)
                            continue

                    was_modified = True
                    px_coords = convert_data_to_pixel(xv, yv)
                    if px_coords is not None:
                        updated_points.append(
                            {"px": px_coords[0], "py": px_coords[1], "x": xv, "y": yv}
                        )

                if was_modified:
                    current_ds["points"] = updated_points
                    st.rerun()

        with tab_export:
            csv_output = create_csv_text()
            st.download_button(
                label="Download CSV File",
                data=csv_output,
                file_name="digitized_data.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )
            st.markdown("**CSV File Preview:**")
            st.code(csv_output, language="csv")


if __name__ == "__main__":
    main()