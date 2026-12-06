"""Plain-language (Hebrew) explanation of a param_sweep.py experiment, from its sweep_metrics.csv.

Used by recon.ipynb (cell S5):
    from sweep_explain import explain_html
    display(HTML(explain_html('spokes', '<slice folder>/spokes/sweep_metrics.csv')))

The rules are simple heuristics on the metrics; they summarise the table, they don't replace
looking at sweep_frames.png and sweep_curves.png.
"""
import math
import re

import pandas as pd

FLICKER_OK = 0.03     # flicker before the injection below 3% of the signal = small
CONVERGED = 0.02      # relative difference below 2% = converged / no real change
SAME = 1e-4           # metrics this close = identical result

KEY_RE = re.compile(r'spf(\d+)_lam([^_]+)_it(\d+)_rho([^_]+)_(TV|LLR)(.*)')


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x


def _pct(x):
    return '—' if math.isnan(x) else f'{x * 100:.1f}%'


def _parse(df):
    rows = []
    for _, r in df.iterrows():
        m = KEY_RE.match(str(r['key']))
        spf, lam, it, rho, regu, rest = m.groups() if m else (0, 'nan', 0, 'nan', '', '')
        if regu == 'TV':
            regu_name = 'TV בזמן ובמרחב' if '-2' in rest else 'TV בזמן'
        else:
            regu_name = 'LLR'
        rows.append(dict(spf=int(spf), lam=float(lam), it=int(it), rho=float(rho), regu=regu_name,
                         frame=_num(r.get('frame_sec')), flicker=_num(r.get('baseline_cv')),
                         peak=_num(r.get('peak_enh')), t_half=_num(r.get('t_half')),
                         tcv=_num(r.get('temporal_cv')), bg=_num(r.get('bg_ratio')),
                         diff=_num(r.get('diff_vs_last')), sec=_num(r.get('seconds'))))
    return rows


def _noise(rows):
    """Flicker before the injection when it exists for every config, otherwise streaks in air."""
    if all(not math.isnan(r['flicker']) for r in rows):
        return 'flicker', 'הרעד לפני ההזרקה', 'רעד'
    if all(not math.isnan(r['bg']) for r in rows):
        return 'bg', 'הפסים באוויר', 'פסים'
    return None, None, None


# ---------------------------------------------------------------------------------------------
def _spokes(rows):
    rows = sorted(rows, key=lambda r: r['spf'])
    a, b = rows[0], rows[-1]
    out = [f"בניסוי הזה משתנה רק מספר ה-spokes לפריים ({', '.join(str(r['spf']) for r in rows)}), "
           f"ו-λ={a['lam']:g} קבוע. פחות spokes = פריים קצר יותר (רזולוציה טובה יותר בזמן) אבל פחות נתונים בכל פריים (יותר פסים)."]
    out.append(f"אורך פריים: מ-{a['frame']:.1f} שניות ({a['spf']} spokes) עד {b['frame']:.1f} שניות ({b['spf']} spokes).")

    d = b['t_half'] - a['t_half']
    if not math.isnan(d) and d > 3:
        out.append(f"חצי-העלייה נמדדת ב-{a['t_half']:.0f} שניות עם {a['spf']} spokes אבל ב-{b['t_half']:.0f} שניות עם {b['spf']}: "
                   f"איחור של {d:.0f} שניות. זה לא שינוי בגוף אלא <b>מריחה בזמן</b>: פריים ארוך מערבב רגעים לפני העלייה ואחריה.")
    elif not math.isnan(d):
        out.append("חצי-העלייה כמעט לא זזה בין ההגדרות, כלומר התזמון נשמר גם בפריימים ארוכים.")

    peaks = [r['peak'] for r in rows]
    if max(peaks) - b['peak'] > 0.03:
        out.append(f"העלייה המקסימלית: עד {_pct(max(peaks))} עם פריימים קצרים, ו-{_pct(b['peak'])} עם {b['spf']} spokes. "
                   "פריים ארוך ממצע את השיא עם רגעים שבהם האות עוד לא עלה.")

    fl = [r for r in rows if not math.isnan(r['flicker'])]
    if fl:
        worst = max(fl, key=lambda r: r['flicker'])
        if worst['flicker'] < FLICKER_OK:
            out.append(f"הרעד לפני ההזרקה קטן בכל ההגדרות שאפשר למדוד (לכל היותר {_pct(worst['flicker'])}, ב-{worst['spf']} spokes), "
                       f"לעומת עלייה של כ-{_pct(max(peaks))}: הפסים והרעש לא מסתירים את האות.")
        else:
            out.append(f"עם {worst['spf']} spokes יש רעד של {_pct(worst['flicker'])} לפני ההזרקה, וזה כבר משמעותי: "
                       "עם מעט spokes כדאי λ גדול יותר (ראי ניסוי lamda).")
        missing = [str(r['spf']) for r in rows if math.isnan(r['flicker'])]
        if missing:
            out.append(f"ב-{', '.join(missing)} spokes אין שני פריימים שלמים לפני ההזרקה, אז אי אפשר למדוד שם רעד (—).")

    if all(not math.isnan(r['bg']) for r in rows):
        out.append(f"פסים באוויר: {_pct(a['bg'])} עם {a['spf']} spokes ו-{_pct(b['bg'])} עם {b['spf']}. "
                   + ("יותר spokes = פחות ארטיפקטים." if a['bg'] > b['bg'] else "ההבדל קטן."))

    ok = [r for r in rows if not math.isnan(r['flicker']) and r['flicker'] < FLICKER_OK]
    if ok and all(not math.isnan(r['bg']) for r in rows):
        min_bg = min(r['bg'] for r in rows)
        ok = [r for r in ok if r['bg'] <= 1.5 * min_bg]
    if ok:
        best = min(ok, key=lambda r: r['frame'])
        names = ', '.join(str(r['spf']) for r in ok)
        out.append(f"<b>המלצה:</b> ההגדרות עם רעד קטן ופסים סבירים: {names} spokes. הכי מהירה ביניהן היא "
                   f"<b>{best['spf']} spokes ({best['frame']:.1f} שניות לפריים)</b>, שנותנת את התזמון הכי מדויק של העלייה.")
    return out


def _lamda(rows, regu_note=''):
    rows = sorted(rows, key=lambda r: r['lam'])
    key, label, short = _noise(rows)
    spf = rows[0]['spf']
    out = [f"בניסוי הזה משתנה רק λ (חוזק הרגולריזציה){regu_note}, עם {spf} spokes לפריים "
           f"({rows[0]['frame']:.1f} שניות). λ קטן מדי: רעש ופסים. λ גדול מדי: העקומה נשטחת או נראית כמו מדרגות."]

    same = [(p, q) for p, q in zip(rows, rows[1:])
            if abs(p['peak'] - q['peak']) < SAME and abs(p['tcv'] - q['tcv']) < SAME]
    for p, q in same:
        out.append(f"λ={p['lam']:g} ו-λ={q['lam']:g} נותנים <b>תוצאה זהה</b>: הרגולריזציה ברוויה "
                   f"(λ/ρ גדול מכל השינויים בין פריימים), אז λ גדול עוד יותר לא משנה כלום.")

    if key:
        lo, hi = rows[0], rows[-1]
        best_noise = min(rows, key=lambda r: r[key])
        out.append(f"{label}: {_pct(lo[key])} ב-λ={lo['lam']:g}, ו-{_pct(best_noise[key])} במינימום (λ={best_noise['lam']:g}).")

    max_peak = max(r['peak'] for r in rows)
    flat = [r for r in rows if r['peak'] < 0.9 * max_peak]
    if flat:
        f0 = flat[0]
        out.append(f"מ-λ={f0['lam']:g} העלייה המקסימלית יורדת ל-{_pct(f0['peak'])} (לעומת {_pct(max_peak)}): "
                   "<b>החלקת יתר</b>, הרגולריזציה מוחקת חלק מהשינוי האמיתי בזמן.")
    else:
        out.append(f"העלייה המקסימלית נשמרת בכל הטווח (בין {_pct(min(r['peak'] for r in rows))} ל-{_pct(max_peak)}): "
                   "אין סימן להחלקת יתר בערכים שנבדקו.")

    good = [r for r in rows if r['peak'] >= 0.95 * max_peak]
    if key and good:
        best = min(good, key=lambda r: (r[key], -r['lam']))
        out.append(f"<b>המלצה:</b> λ={best['lam']:g}: הכי מעט {short} מבין ההגדרות שעדיין שומרות על העלייה "
                   "(לפחות 95% מהשיא). בדקי בעקומות שהיא חלקה בלי מדרגות.")
    return out


def _iters(rows):
    rows = sorted(rows, key=lambda r: r['it'])
    last = rows[-1]
    out = [f"בניסוי הזה משתנה רק מספר האיטרציות ({', '.join(str(r['it']) for r in rows)}). "
           f"diff_vs_last = כמה כל תוצאה שונה מהתוצאה של {last['it']} איטרציות. אם הוא קטן, הפותר כבר התכנס."]
    for r in rows[:-1]:
        verdict = 'כמעט זהה' if r['diff'] < CONVERGED else 'עדיין שונה'
        out.append(f"{r['it']} איטרציות: שונה ב-{_pct(r['diff'])} ({verdict}), זמן {r['sec']:.0f} שניות.")
    prev = rows[-2] if len(rows) > 1 else None
    if prev is not None:
        if prev['diff'] < CONVERGED:
            out.append(f"בין {prev['it']} ל-{last['it']} איטרציות כמעט אין הבדל: <b>יש התכנסות</b>.")
        else:
            out.append(f"גם בין {prev['it']} ל-{last['it']} איטרציות יש הבדל של {_pct(prev['diff'])}: "
                       "<b>הפותר עוד לא התכנס</b>, ומה שרואים תלוי גם בנקודת העצירה ולא רק ב-λ.")
    ten = next((r for r in rows if r['it'] == 10), None)
    if ten is not None and ten is not last:
        if ten['diff'] < CONVERGED:
            out.append("<b>מסקנה:</b> 10 איטרציות (ההגדרה של השחזור הראשי) מספיקות.")
        else:
            enough = next((r for r in rows if r['diff'] < CONVERGED), last)
            out.append(f"<b>מסקנה:</b> 10 איטרציות עוצרות מוקדם (הבדל של {_pct(ten['diff'])}). "
                       f"כדאי לפחות {enough['it']} איטרציות כשמשווים פרמטרים.")
    return out


def _rho(rows):
    rows = sorted(rows, key=lambda r: r['rho'])
    others = [r for r in rows if not math.isnan(r['diff']) and r['diff'] > 0]
    worst = max((r['diff'] for r in others), default=0)
    rhos = ', '.join(format(r['rho'], 'g') for r in rows)
    out = [f"בניסוי הזה משתנה רק ρ, פרמטר פנימי של הפותר ADMM ({rhos}), "
           f"עם {rows[0]['it']} איטרציות. בתיאוריה ρ משנה רק את מהירות ההתכנסות, לא את התשובה הסופית."]
    if worst < CONVERGED:
        out.append(f"ההבדל הגדול ביותר בין התוצאות הוא {_pct(worst)}: <b>ρ כמעט לא משנה</b>, כלומר הפותר התכנס ואפשר לסמוך על התוצאות.")
    else:
        out.append(f"ההבדל בין התוצאות מגיע ל-{_pct(worst)}: <b>ρ משנה את התוצאה</b>, סימן שהפותר עוד לא התכנס ב-{rows[0]['it']} איטרציות. "
                   "לכן גם השוואות של λ ב-10 איטרציות מושפעות מ-ρ ומנקודת העצירה.")
    return out


# ---------------------------------------------------------------------------------------------
# Convergence experiments (convergence.py): conv_rho, conv_long, conv_lamda

def _conv_rho(df, folder):
    import json, os
    rows = df.sort_values('rho')
    n = int(rows['iters'].iloc[0])
    out = [f"ניסוי A: אותה בעיה (36 קווים לפריים, TV בזמן, λ=0.001) נפתרה עם כמה ערכי ρ, {n} איטרציות כל אחד, "
           "ובכל איטרציה נמדד כמה הפותר עוד רחוק מהפתרון. ρ לא אמור לשנות את התשובה הסופית, רק את המהירות שמגיעים אליה."]
    best = rows[rows['best'].astype(str) == 'yes']
    if len(best):
        b = best.iloc[0]
        out.append(f"<b>ρ הכי מהיר: {b['rho']:g}</b>. אחריו פער האילוץ (‖Gx−z‖, הגרף השמאלי) הוא {_pct(_num(b['res_end']))} "
                   f"והתמונה זזה {_pct(_num(b['chg_end']))} באיטרציה האחרונה. הוא נשמר ב-best_rho.json וניסויים B ו-C משתמשים בו.")
    slow = rows.iloc[0]
    if len(best) and slow['rho'] != best.iloc[0]['rho']:
        out.append(f"לעומת זאת ב-ρ={slow['rho']:g} פער האילוץ נשאר {_pct(_num(slow['res_end']))}: "
                   "הפותר עוד לא סיים, גם אם התמונה כבר כמעט לא זזה. לכן 'התמונה לא משתנה' לבד לא מוכיח התכנסות.")
    agr = os.path.join(folder, 'conv_agreement.csv')
    if os.path.exists(agr):
        a = pd.read_csv(agr)
        parts = ', '.join(f"{int(r.iteration)} איט׳: {_pct(r.max_diff)}" for r in a.itertuples())
        out.append(f"ההבדל הגדול ביותר בין התמונות של ערכי ρ שונים: {parts}.")
        last = a.iloc[-1]
        if last['max_diff'] < CONVERGED:
            out.append(f"<b>מסקנה:</b> אחרי {int(last.iteration)} איטרציות כל ערכי ρ נותנים כמעט אותה תמונה: יש התכנסות, "
                       "וכל הבדל גדול בין ערכי ρ בניסוי rho נבע מעצירה מוקדמת.")
        else:
            out.append(f"<b>מסקנה:</b> גם אחרי {int(last.iteration)} איטרציות ההבדל הוא {_pct(last.max_diff)}: "
                       "הפותר איטי מאוד בבעיה הזאת. ערכי ρ הקטנים כנראה עוד רחוקים; סמכי על ה-ρ הכי מהיר.")
    pk = rows['peak_enh'].map(_num)
    if pk.notna().all():
        out.append(f"העלייה המקסימלית בנגע לפי ρ: " + ', '.join(f"ρ={r:g}: {_pct(v)}" for r, v in zip(rows['rho'], pk)) + '.')
    return out


def _short_long(df, what):
    out = []
    n = int(df['iters'].max())
    for setting, g in df.groupby('setting', sort=False):
        s = g[g['iters'] == g['iters'].min()].iloc[0]
        l = g[g['iters'] == g['iters'].max()].iloc[0]
        ps, pl = _num(s['peak_enh']), _num(l['peak_enh'])
        d = _num(s.get('img_diff'))
        verdict = 'כמעט זהה' if d < CONVERGED else 'שונה'
        out.append(f"<b>{setting}</b>: התמונה אחרי {int(s['iters'])} איטרציות שונה ב-{_pct(d)} מזו של {n} ({verdict}); "
                   f"העלייה בנגע {_pct(ps)} ← {_pct(pl)}.")
    return out


def _rank(df, col, it):
    g = df[df['iters'] == it]
    return list(g.sort_values(col, ascending=False)['setting'])


def _conv_long(df, folder):
    n = int(df['iters'].max())
    out = [f"ניסוי B: ההגדרות הכי טובות מהסריקה הקודמת רצו פעם 10 איטרציות (כמו השחזור הראשי) ופעם {n}, "
           "עם ה-ρ שנבחר בניסוי A. אם 10 ו-{n} כמעט זהים, 10 איטרציות מספיקות לשחזור הזה.".replace('{n}', str(n))]
    out += _short_long(df, 'setting')
    big = df.groupby('setting')['img_diff'].max().map(_num)
    if (big < CONVERGED).all():
        out.append(f"<b>מסקנה:</b> כל ההגדרות כמעט לא משתנות בין 10 ל-{n} איטרציות: 10 מספיקות.")
    else:
        bad = ', '.join(big[big >= CONVERGED].index)
        out.append(f"<b>מסקנה:</b> ב-{bad} יש עוד שינוי אחרי 10 איטרציות; לשחזור הסופי עם ההגדרה הזאת כדאי יותר איטרציות. "
                   "בדקי בעקומות אם השינוי בצורת העלייה או רק ברמת הרעש.")
    if df['peak_enh'].notna().all():
        r10, rn = _rank(df, 'peak_enh', 10), _rank(df, 'peak_enh', n)
        if r10 == rn:
            out.append("סדר ההגדרות לפי גובה העלייה זהה ב-10 וב-" + str(n) + " איטרציות, אז ההשוואה ביניהן ב-10 איטרציות הוגנת.")
        else:
            out.append(f"סדר ההגדרות לפי גובה העלייה משתנה: ב-10 איטרציות {' > '.join(r10)}, ב-{n} {' > '.join(rn)}. "
                       "השוואה ב-10 איטרציות עלולה להטעות.")
    return out


def _conv_lamda(df, folder):
    n = int(df['iters'].max())
    out = [f"ניסוי C: אותה סריקת λ (36 קווים לפריים, TV בזמן), פעם ב-10 איטרציות ופעם ב-{n}. "
           "השאלה: האם ההמלצה על λ נשארת אחרי שהפותר מתכנס?"]
    out += _short_long(df, 'setting')
    for it in (10, n):
        g = df[df['iters'] == it].copy()
        g['lam'] = g['key'].map(lambda k: float(KEY_RE.match(k).group(2)) if KEY_RE.match(k) else math.nan)
        g['pk'] = g['peak_enh'].map(_num)
        noise = 'baseline_cv' if g['baseline_cv'].map(_num).notna().all() else 'bg_ratio'
        g['nz'] = g[noise].map(_num)
        top = g['pk'].max()
        ok = g[g['pk'] >= 0.95 * top]
        if len(ok):
            b = ok.sort_values('nz').iloc[0]
            out.append(f"ב-{it} איטרציות: λ מומלץ = <b>{b['lam']:g}</b> (הכי מעט רעש מבין אלה ששומרים 95% מהשיא, שיא {_pct(b['pk'])}).")
    return out


CONV_EXPLAINERS = {'conv_rho': _conv_rho, 'conv_long': _conv_long, 'conv_lamda': _conv_lamda}


LEGEND = ("<b>המדדים:</b> רעד לפני ההזרקה (baseline_cv) = כמה האות בריבוע זז כשהוא אמור להיות שטוח; "
          "עלייה מקסימלית (peak_enh) = בכמה האות עלה אחרי חומר הניגוד; חצי-עלייה (t_half) = מתי העלייה הגיעה לחצי; "
          "פסים באוויר (bg_ratio) = ארטיפקטים מחוץ לגוף; diff_vs_last = הבדל מהשורה האחרונה בטבלה; img_diff = הבדל בין 10 איטרציות לריצה הארוכה.")


def explain(name, csv_path):
    import os
    if name in CONV_EXPLAINERS:
        df = pd.read_csv(csv_path)
        if df.empty:
            return ['אין תוצאות בניסוי הזה.']
        return CONV_EXPLAINERS[name](df, os.path.dirname(csv_path)) + [LEGEND]
    rows = _parse(pd.read_csv(csv_path))
    if not rows:
        return ['אין תוצאות בניסוי הזה.']
    if name == 'spokes':
        out = _spokes(rows)
    elif name.startswith('lamda'):
        out = _lamda(rows)
    elif name == 'iters':
        out = _iters(rows)
    elif name == 'rho':
        out = _rho(rows)
    elif name.startswith('regu'):
        regu = rows[0]['regu']
        out = _lamda(rows, regu_note=f", עם רגולריזציה מסוג {regu} (סקאלת λ שונה לכל סוג, אז משווים בתוך הסוג)")
    else:
        out = []
    return out + [LEGEND]


def explain_html(name, csv_path):
    items = ''.join(f'<li style="margin-bottom:6px">{s}</li>' for s in explain(name, csv_path))
    return (f'<div dir="rtl" style="text-align:right;font-size:15px;line-height:1.6">'
            f'<h3 style="margin:4px 0">מה רואים בניסוי {name}</h3><ul>{items}</ul></div>')


if __name__ == '__main__':
    import sys
    for line in explain(sys.argv[1], sys.argv[2]):
        print('-', re.sub('<[^>]+>', '', line))
