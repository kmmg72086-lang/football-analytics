import os
from datetime import date, timedelta
from math import exp, factorial
from typing import Optional

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(page_title="Football Intelligence", page_icon="⚽", layout="wide")

API_BASE = "https://api.football-data.org/v4"
# ملاحظة: football-data.org لا يغطي الدوري المصري، فتم حذفه من القائمة
COMPETITIONS = {
    "Premier League": "PL",
    "La Liga": "PD",
    "Bundesliga": "BL1",
    "Serie A": "SA",
    "Ligue 1": "FL1",
    "Champions League": "CL",
}

def api_get(path: str, token: str):
    response = requests.get(
        f"{API_BASE}{path}",
        headers={"X-Auth-Token": token},
        timeout=25,
    )
    if response.status_code == 403:
        raise RuntimeError("مفتاح API غير صالح أو لا يملك صلاحية لهذه البطولة.")
    if response.status_code == 429:
        raise RuntimeError("تم تجاوز حد الطلبات المجاني. انتظر قليلًا ثم حاول مجددًا.")
    response.raise_for_status()
    return response.json()

def demo_matches(selected_day: date) -> pd.DataFrame:
    rows = [
        ["Manchester City", "Arsenal", "Premier League", "2026-12-06", "17:30", "SCHEDULED"],
        ["Liverpool", "Chelsea", "Premier League", "2026-12-06", "20:00", "SCHEDULED"],
        ["Real Madrid", "Barcelona", "La Liga", "2026-12-06", "21:00", "SCHEDULED"],
        ["Bayern Munich", "Dortmund", "Bundesliga", "2026-12-06", "19:30", "SCHEDULED"],
    ]
    df = pd.DataFrame(rows, columns=["Home", "Away", "Competition", "Date", "Time", "Status"])
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    return df[df["Date"] == selected_day].reset_index(drop=True)

def get_matches(selected_day: date, competitions: list[str], token: str) -> pd.DataFrame:
    all_rows = []
    errors = []
    for comp_name in competitions:
        code = COMPETITIONS[comp_name]
        try:
            data = api_get(
                f"/competitions/{code}/matches?dateFrom={selected_day.isoformat()}&dateTo={selected_day.isoformat()}",
                token,
            )
        except Exception as e:
            # لا نوقف كل البحث لو بطولة واحدة فشلت
            errors.append(f"{comp_name}: {e}")
            continue
        for match in data.get("matches", []):
            utc = match.get("utcDate", "")
            local_time = pd.to_datetime(utc, utc=True).tz_convert("Africa/Cairo")
            all_rows.append({
                "Home": match["homeTeam"]["name"],
                "Away": match["awayTeam"]["name"],
                "Competition": comp_name,
                "Date": local_time.date(),
                "Time": local_time.strftime("%H:%M"),
                "Status": match.get("status", ""),
                "Home ID": match["homeTeam"].get("id"),
                "Away ID": match["awayTeam"].get("id"),
                "Match ID": match.get("id"),
            })
    if errors and not all_rows:
        raise RuntimeError(" | ".join(errors))
    return pd.DataFrame(all_rows)

def team_recent_matches(team_id: int, token: str, limit: int = 10) -> pd.DataFrame:
    data = api_get(f"/teams/{team_id}/matches?status=FINISHED&limit={limit}", token)
    rows = []
    for m in data.get("matches", []):
        score = m.get("score", {}).get("fullTime", {})
        home_goals, away_goals = score.get("home"), score.get("away")
        if home_goals is None or away_goals is None:
            continue
        is_home = m["homeTeam"]["id"] == team_id
        rows.append({
            "scored": home_goals if is_home else away_goals,
            "conceded": away_goals if is_home else home_goals,
            "opponent": m["awayTeam"]["name"] if is_home else m["homeTeam"]["name"],
            "venue": "Home" if is_home else "Away",
        })
    return pd.DataFrame(rows)

def poisson_probability(lam: float, goals: int) -> float:
    return exp(-lam) * (lam ** goals) / factorial(goals)

def outcome_probabilities(home_xg: float, away_xg: float):
    home_win = draw = away_win = 0.0
    over_15 = over_25 = over_35 = btts = 0.0
    max_goals = 10
    for h in range(max_goals + 1):
        ph = poisson_probability(home_xg, h)
        for a in range(max_goals + 1):
            p = ph * poisson_probability(away_xg, a)
            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p
            if h + a >= 2: over_15 += p
            if h + a >= 3: over_25 += p
            if h + a >= 4: over_35 += p
            if h > 0 and a > 0: btts += p
    return {
        "Home win": home_win, "Draw": draw, "Away win": away_win,
        "Over 1.5": over_15, "Over 2.5": over_25, "Over 3.5": over_35,
        "BTTS": btts,
    }

def estimate_team_strength(recent: pd.DataFrame):
    if recent.empty:
        return None
    # Small-sample estimate: blend recent scoring/conceding with a conservative baseline.
    scored = float(recent["scored"].mean())
    conceded = float(recent["conceded"].mean())
    return scored, conceded

def estimate_match(home_recent: pd.DataFrame, away_recent: pd.DataFrame):
    hs, hc = estimate_team_strength(home_recent)
    ass, ac = estimate_team_strength(away_recent)
    # Home advantage is a modest adjustment, not a guarantee.
    home_lambda = max(0.15, (hs + ac) / 2 * 1.08)
    away_lambda = max(0.15, (ass + hc) / 2 * 0.92)
    return home_lambda, away_lambda

def pct(x):
    return f"{x * 100:.1f}%"

st.title("⚽ Football Intelligence")
st.caption("لوحة شخصية لتحليل المباريات — تقديرات إحصائية وليست ضمانًا للنتائج.")

with st.sidebar:
    st.header("الإعدادات")
    selected_day = st.date_input("تاريخ المباريات", value=date.today())
    chosen_comps = st.multiselect(
        "البطولات",
        list(COMPETITIONS.keys()),
        default=["Premier League", "La Liga", "Bundesliga", "Serie A", "Ligue 1", "Champions League"],
    )
    token = st.text_input(
        "Football-Data API Token",
        value=os.getenv("FOOTBALL_DATA_TOKEN", ""),
        type="password",
        help="يمكنك تركه فارغًا لاستخدام وضع العرض التجريبي. أدخل رمز API للحصول على المباريات الفعلية.",
    )
    use_demo = st.toggle("وضع تجريبي", value=not bool(token))
    st.divider()
    st.caption("مصدر البيانات الفعلية: football-data.org. التغطية تختلف حسب البطولة والخطة.")

tab1, tab2, tab3 = st.tabs(["مباريات اليوم", "تحليل مباراة", "سجل التوقعات"])

with tab1:
    st.subheader(f"المباريات — {selected_day.strftime('%Y-%m-%d')}")
    if use_demo or not token:
        matches = demo_matches(selected_day)
        st.info("أنت في الوضع التجريبي. البيانات المعروضة أمثلة توضيحية وليست مباريات مؤكدة أو بيانات مباشرة.")
    else:
        try:
            matches = get_matches(selected_day, chosen_comps, token)
        except Exception as e:
            matches = pd.DataFrame()
            st.error(f"تعذر جلب المباريات: {e}")
    if matches.empty:
        st.warning("لا توجد مباريات متاحة لهذا التاريخ والبطولات المختارة، أو أن مصدر البيانات لا يغطيها.")
    else:
        st.dataframe(matches, width="stretch", hide_index=True)
        st.metric("عدد المباريات المعروضة", len(matches))

with tab2:
    st.subheader("تحليل مباراة")
    home_lambda = away_lambda = None
    home_name = away_name = ""
    if use_demo or not token:
        st.info("لإجراء تحليل مبني على بيانات فعلية، أدخل API Token وأوقف وضع العرض التجريبي.")
        home_name = st.text_input("الفريق صاحب الأرض", "Manchester City")
        away_name = st.text_input("الفريق الضيف", "Arsenal")
        c1, c2 = st.columns(2)
        with c1:
            home_scored = st.number_input("متوسط أهداف صاحب الأرض في آخر مبارياته", 0.0, 5.0, 2.0, 0.1)
            home_conceded = st.number_input("متوسط الأهداف المستقبلة لصاحب الأرض", 0.0, 5.0, 0.8, 0.1)
        with c2:
            away_scored = st.number_input("متوسط أهداف الفريق الضيف", 0.0, 5.0, 1.7, 0.1)
            away_conceded = st.number_input("متوسط الأهداف المستقبلة للفريق الضيف", 0.0, 5.0, 1.0, 0.1)
        home_lambda = max(0.15, (home_scored + away_conceded) / 2 * 1.08)
        away_lambda = max(0.15, (away_scored + home_conceded) / 2 * 0.92)
    else:
        try:
            all_matches = get_matches(selected_day, chosen_comps, token)
        except Exception as e:
            all_matches = pd.DataFrame()
            st.error(f"تعذر جلب المباريات: {e}")
        if not all_matches.empty and "Home ID" in all_matches.columns:
            labels = [
                f"{r['Home']} vs {r['Away']} — {r['Competition']}"
                for _, r in all_matches.iterrows()
            ]
            selected_label = st.selectbox("اختر مباراة", labels)
            row = all_matches.iloc[labels.index(selected_label)]
            home_name, away_name = row["Home"], row["Away"]
            try:
                home_recent = team_recent_matches(int(row["Home ID"]), token)
                away_recent = team_recent_matches(int(row["Away ID"]), token)
                if home_recent.empty or away_recent.empty:
                    st.warning("لا توجد مباريات سابقة كافية لأحد الفريقين لإجراء التحليل.")
                else:
                    if len(home_recent) < 3 or len(away_recent) < 3:
                        st.warning("العينة المتاحة أقل من 3 مباريات لأحد الفريقين؛ التقدير قد يكون ضعيفًا.")
                    home_lambda, away_lambda = estimate_match(home_recent, away_recent)
                    with st.expander("عرض عينة آخر المباريات"):
                        st.write(f"آخر مباريات {home_name}")
                        st.dataframe(home_recent, width="stretch", hide_index=True)
                        st.write(f"آخر مباريات {away_name}")
                        st.dataframe(away_recent, width="stretch", hide_index=True)
            except Exception as e:
                st.error(f"تعذر تحميل تاريخ الفريقين: {e}")
                home_lambda = away_lambda = None
        else:
            st.warning("لا توجد مباراة متاحة للتحليل في التاريخ المختار.")
    if home_lambda is not None and away_lambda is not None:
        probs = outcome_probabilities(home_lambda, away_lambda)
        st.markdown(f"### {home_name} ضد {away_name}")
        m1, m2, m3 = st.columns(3)
        m1.metric("أهداف متوقعة لصاحب الأرض", f"{home_lambda:.2f}")
        m2.metric("أهداف متوقعة للضيف", f"{away_lambda:.2f}")
        m3.metric("إجمالي الأهداف المتوقع", f"{home_lambda + away_lambda:.2f}")
        st.markdown("#### الاحتمالات التقديرية")
        labels = {
            "Home win": "فوز صاحب الأرض", "Draw": "تعادل", "Away win": "فوز الضيف",
            "Over 1.5": "أكثر من 1.5 هدف", "Over 2.5": "أكثر من 2.5 هدف",
            "Over 3.5": "أكثر من 3.5 هدف", "BTTS": "الفريقان يسجلان",
        }
        output = pd.DataFrame([
            {"السوق": labels[k], "الاحتمال": v, "النسبة": pct(v)}
            for k, v in probs.items()
        ])
        st.dataframe(output[["السوق", "النسبة"]], width="stretch", hide_index=True)
        chart = px.bar(output, x="السوق", y="الاحتمال", range_y=[0, 1], title="الاحتمالات المحسوبة")
        st.plotly_chart(chart, width="stretch")
        st.caption("النموذج يستخدم توزيع Poisson وتقديرات مبنية على متوسط الأهداف. لا يتضمن حاليًا الإصابات أو التشكيلات أو xG أو الركنيات أو البطاقات. لا تعتبر النسب توصية مراهنة.")

with tab3:
    st.subheader("سجل التوقعات")
    st.write("هذه النسخة لا تحفظ التوقعات تلقائيًا بعد. يمكن إضافة قاعدة بيانات وسجل تقييم في المرحلة التالية.")
    st.info("لاختبار النموذج بشكل صحيح، احفظ توقعات ما قبل المباراة ثم قارنها بالنتيجة الفعلية، ولا تقيّم النموذج على مباريات استُخدمت في تدريبه.")

st.divider()
st.caption("نسخة أولية شخصية. التوقعات احتمالية وقد تخطئ؛ لا تستخدمها كضمان أو كبديل عن التحقق من البيانات.")
