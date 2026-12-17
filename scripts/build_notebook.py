"""분석 노트북(veg_price_forecast.ipynb)을 만든다.
실행(프로젝트 폴더에서): python scripts/build_notebook.py && jupyter nbconvert --execute --inplace --ExecutePreprocessor.timeout=-1 veg_price_forecast.ipynb
사전 준비: collect_weather.py → build_auction.py → build_prices.py → build_retail.py → build_dataset.py
"""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 이상기후 시대, 채소값을 한 달 먼저 읽기
가락시장 경매 1,865만 건과 주산지 9곳의 날씨로 채소 14개 품목의 1·2·4주 뒤 도매가를 예측하고, 크게 뛸 품목을 미리 표시하는 프로젝트입니다.

진행 기간: 2026-12-13 ~ 2026-12-17 (기획 → 수집·정제 → 탐색 → 모델링 → 마무리, 하루씩)

12월인데 서울에 장맛비 같은 비가 왔습니다. 12월 5일 하루 강수량이 12월 기준 역대 3위였고, 비가 며칠씩 이어지는 사이 기온은 평년보다 5℃ 넘게 높았습니다.
그리고 시금치·상추 값이 올랐다는 기사가 나왔습니다. 날씨가 이상하면 채소값이 튄다는 건 다들 아는 얘기인데, **얼마나, 몇 주 뒤에** 튀는지를 미리 알 수 있는지 확인해 보고 싶었습니다.

문제 정의, 범위, 가설, 성공 기준은 [`docs/project_plan.md`](docs/project_plan.md)에 먼저 적어 두고 시작했습니다. 요약하면:

> 매주 월요일, 지난주까지의 경락가와 주산지 날씨만 보고 14개 품목의 1·2·4주 뒤 도매가를 예측하고, 4주 안에 30% 이상 뛸 품목을 표시한다.

| 가설 | 내용 |
|---|---|
| H1 | 날씨를 넣으면 가격 이력만 쓴 모델보다 4주 뒤 예측 오차가 5% 이상 준다 |
| H2 | 날씨가 가격에 닿는 시차는 품목마다 다르다. 잎채소는 1~2주, 노지·저장 채소는 1~2달 |
| H3 | 날씨가 "4주 안 30% 급등" 경보의 재현율을 높인다 |
| H4 | 극한 기상 뒤 가격 변화는 평소보다 크고, 그런 날씨가 최근 잦아졌다 |
| H5 | 도매가가 오르면 소매가도 따라 오르지만 늦고 덜 오른다. 내릴 때는 더 늦다 |

순서: 데이터 → 지금 채소값 → 날씨는 정말 이상해졌나 → 날씨 충격 뒤 가격 → 예측 모델 → 무엇을 보고 맞히나 → 급등 경보 → 도매가와 소매가 → 12월 예보 → 정리와 회고
""")
code("""
import os, sys, json, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib as mpl
import lightgbm as lgb, shap, statsmodels.api as sm
from sklearn.metrics import precision_recall_curve, average_precision_score
warnings.filterwarnings('ignore')
ROOT = '../' if os.path.exists('../figures') else ''
sys.path.insert(0, ROOT + 'scripts')
from retail_index import retail_index
mpl.rcParams.update({'font.family': 'NanumBarunGothic', 'axes.unicode_minus': False, 'figure.dpi': 110,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': '#666666',
    'xtick.color': '#666666', 'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e7e7e7', 'grid.linewidth': .8,
    'axes.axisbelow': True, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False})
INK, INK2, GRAY, LGRAY = '#191919', '#666666', '#9c9c9c', '#d4d4d4'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
# 품목군 색은 끝까지 고정
GROUPS = ['잎채소', '열매채소', '노지·저장']
GCOL = dict(zip(GROUPS, [AQUA, ORANGE, BLUE]))
FIG, DATA, OUT = ROOT + 'figures/', ROOT + 'data/', ROOT + 'portfolio_data/'
os.makedirs(FIG, exist_ok=True); os.makedirs(OUT, exist_ok=True)
def save(fig, name): fig.savefig(FIG + name, dpi=160, bbox_inches='tight', facecolor='white')
ST = {}
ds = pd.read_parquet(DATA + 'dataset.parquet').sort_values(['item', 'week']).reset_index(drop=True)
wk = pd.read_parquet(DATA + 'weather_weekly.parquet')
prices = pd.read_parquet(DATA + 'prices_weekly.parquet')
ITEMS = ds.drop_duplicates('item').sort_values(['group', 'item']).set_index('item').group
ITEM_ORDER = sorted(ITEMS.index, key=lambda i: (GROUPS.index(ITEMS[i]), i))
""")

md("""
## 1. 데이터
| 자료 | 출처 | 쓴 것 |
|---|---|---|
| 가락시장 경매 결과 (OA-2662) | 서울 열린데이터광장 | 낱건 경락가, 2018-06 ~ 2026-11. 채소 15개 분류만 추려 1,865만 건 |
| 생필품 농수축산물 가격 (OA-1170) | 서울 열린데이터광장 | 시장·마트 소매가, 2018 ~ 2026-12 중순 (2022년 파일은 형식이 깨져 못 읽음) |
| 지상(ASOS) 시간자료 (15057210) | 기상청, 공공데이터포털 | 주산지 9곳 + 서울, 기온·강수·일조 → 일·주 단위 |

예측 대상은 **품목별 주간 도매가**입니다. 특·상 등급 낱건의 kg당 가격 중앙값을 주(월~일) 단위로 냈습니다.

정리하면서 걸렸던 것들:
- **품종명이 중간에 사라집니다.** 2024년 상반기까지는 `[배추]배추(알배기)`, `[배추]얼갈이`처럼 품종이 붙어 있는데, 그 뒤로는 그냥 `배추`입니다. 통배추와 얼갈이가 섞이면 kg당 가격이 두세 배 차이 나서 그대로 쓸 수 없었습니다. 포장 단위로 고정해서(배추 10kg, 무 20kg, 상추 4kg 등) 2024년 앞뒤 가격이 이어지는 걸 분기별로 확인했습니다.
- **파일 형식이 해마다 다릅니다.** 구분자가 `;`인 해, 2020년 7·8월처럼 열이 하나 더 붙은 달, 2024년 12월처럼 줄 끝에 쉼표가 붙은 달이 있습니다. 처음엔 2020년 여름이 통째로 비어 있어서 "긴 장마 해인데 왜 없지" 하고 다시 봤더니 열 개수 문제였습니다.
- **2025년부터 낱건 수가 1/5로 줄었습니다.** 같은 거래를 더 묶어서 올리는 걸로 보입니다. 그래서 거래 건수 자체는 공급량으로 쓰지 않고, 품목별 최근 8주 대비 비율로만 썼습니다.
- **주산지 날씨**는 그 주 낱건에서 가장 많이 나온 시도를 보고 관측소를 붙였습니다. 여름 배추는 강원(대관령), 겨울 배추는 전남(해남)으로 자연스럽게 바뀝니다. 진도 관측소는 2019년 9월 뒤로 시간자료가 비어 있어서 뺐습니다.
""")
code("""
print(ds.shape, ds.item.nunique(), '개 품목', ds.week.min().date(), '~', ds.week.max().date())
spec = prices.groupby('item').agg(주=('week', 'size'), 주평균_낱건=('lots', 'mean'), kg당_중앙값=('price', 'median')).round(0)
spec['품목군'] = ITEMS; print(spec.loc[ITEM_ORDER])
print(ds.stn.value_counts())
ST['n_rows'] = int(len(ds)); ST['n_items'] = int(ds.item.nunique()); ST['n_lots'] = 18648830
""")

md("""
## 2. 지금 채소값은 어떤 상태인가
품목마다 가격 수준이 달라서 **평년비**로 봤습니다. 평년은 1·2·3년 전 같은 주(앞뒤 1주 포함) 가격의 평균입니다. 100보다 크면 평년보다 비싼 겁니다.
""")
code("""
h = ds[ds.week >= '2024-01-01'].copy()
h['ym'] = h.week.dt.to_period('M')
hm = h.groupby(['item', 'ym']).rel_norm.mean().unstack()
hm = (np.exp(hm) * 100).loc[ITEM_ORDER]
cmap = mpl.colors.LinearSegmentedColormap.from_list('dv', ['#257de0', '#efefef', '#f47230'])
norm = mpl.colors.TwoSlopeNorm(vmin=40, vcenter=100, vmax=250)
fig, ax = plt.subplots(figsize=(12, 5.6))
im = ax.imshow(hm.values, aspect='auto', cmap=cmap, norm=norm)
ax.set_yticks(range(len(hm))); ax.set_yticklabels([f'{i}  ' for i in hm.index])
for i, it in enumerate(hm.index): ax.get_yticklabels()[i].set_color(GCOL[ITEMS[it]])
ax.set_xticks(range(0, hm.shape[1], 3)); ax.set_xticklabels([str(c)[2:].replace('-', '.') for c in hm.columns[::3]])
ax.grid(False)
for j in range(hm.shape[1] - 2, hm.shape[1]):
    for i in range(len(hm)):
        v = hm.values[i, j]
        if np.isfinite(v): ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7.5, color=INK if 60 < v < 180 else 'white')
cb = fig.colorbar(im, ax=ax, fraction=.025, pad=.01); cb.set_label('평년 = 100'); cb.outline.set_visible(False)
ax.set_title('품목별 월평균 평년비 (2024.01 ~ 2026.11) · 품목 이름 색 = 품목군', pad=10)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GCOL[g], label=g) for g in GROUPS], loc='upper left', bbox_to_anchor=(0, -.08), ncol=3, fontsize=9)
save(fig, 'fig1_price_heatmap.png'); plt.show()
now = (np.exp(ds[ds.week >= '2026-11-02'].groupby('item').rel_norm.mean()) * 100).round(0).sort_values(ascending=False)
print(now); ST['nov26_rel'] = now.to_dict()
""")
md("""
11월 들어 잎채소가 확 올랐습니다. 11월 평년비가 상추 175, 깻잎 154, 시금치 147이고, 11월 마지막 주 상추는 평년의 2.4배였습니다. 10월까지만 해도 상추는 평년의 1/3 수준이었으니 한 달 사이에 판이 뒤집힌 셈입니다.
반대로 배추(73)·무(77)·토마토(53)·파(62)는 평년보다 한참 쌉니다. "채소값이 올랐다"는 말은 반만 맞고, 지금은 **잎채소만** 비쌉니다.

2024년 가을 배추·무 파동(평년의 2배 가까이)도 그대로 보입니다. 그해 9월은 기록적인 늦더위였습니다.
""")

md("""
## 3. 날씨는 정말 이상해졌나
주산지 8곳(서울 제외)의 주 단위 날씨를 해마다 셌습니다. 기준은 기획서에 적은 대로입니다.
- 긴 흐림: 2주 일조시간이 평년보다 20시간 이상 적음 (하루 1.5시간쯤 해가 덜 난 셈)
- 폭우: 한 주 강수 80mm 이상
- 폭염: 한 주에 33℃ 이상인 날 3일 이상

평년은 2018-07 ~ 2025-12의 같은 날짜(앞뒤 15일) 평균이라, 길게 보는 기후 평년과는 다릅니다. "최근 8년 안에서 상대적으로" 보는 기준입니다.
""")
code("""
w8 = wk[wk.stn != '서울'].sort_values(['stn', 'week']).copy()
w8['sun2'] = w8.groupby('stn').sun_anom.transform(lambda s: s.rolling(2).sum())
w8['yr'] = w8.week.dt.year
w8 = w8[(w8.week >= '2019-01-01')]
freq = w8.groupby('yr').agg(긴흐림=('sun2', lambda s: (s <= -20).mean() * 52), 폭우=('rain', lambda s: (s >= 80).mean() * 52),
                            폭염=('heat', lambda s: (s >= 3).mean() * 52), 기온편차=('t_anom', 'mean'))
print(freq.round(2))
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharex=True)
for ax, (c, lab) in zip(axs, [('긴흐림', '긴 흐림'), ('폭우', '폭우'), ('폭염', '폭염')]):
    v = freq[c]; cols = [LGRAY if y < 2023 else INK2 for y in v.index]
    ax.bar(v.index, v.values, color=cols, width=.62)
    for x, y in zip(v.index, v.values): ax.text(x, y + v.max() * .02, f'{y:.1f}', ha='center', va='bottom', fontsize=8.5, color=INK2)
    ax.set_title(lab, fontsize=12); ax.set_xticks(v.index); ax.set_xticklabels([f"'{str(y)[2:]}" for y in v.index], fontsize=9)
axs[0].set_ylabel('관측소 1곳당 해마다 몇 주')
fig.suptitle('주산지 8곳 평균, 한 해에 극한 날씨가 몇 주였나 (2026은 12월 중순까지)', x=.01, ha='left', fontsize=13, fontweight='bold', y=1.04)
save(fig, 'fig2_weather_freq.png'); plt.show()
ST['weather_freq'] = freq.round(2).to_dict()
recent = w8[w8.week >= '2026-10-26'].groupby('week')[['sun_anom', 'rain', 't_anom']].mean().round(1)
print(recent); ST['recent_weather'] = {str(k.date()): v for k, v in recent.to_dict('index').items()}
""")
md("""
긴 흐림이 눈에 띄게 늘었습니다. 2019~2022년에는 관측소 1곳당 한 해 6~7주였는데 2023년부터는 10~14주입니다. 폭염 주도 2024년부터 두 배가 넘습니다. 폭우는 해마다 들쭉날쭉해서 뚜렷한 추세는 안 보입니다.
H4의 뒷부분("그런 날씨가 최근 잦아졌다")은 긴 흐림과 폭염에 대해서는 맞습니다.

올가을은 더 두드러집니다. 10월 말부터 주산지 평균 일조가 6주 연속 평년보다 모자랐고, 12월 첫 주(12/7 주)에는 한 주에 28시간이 모자랐습니다. 그 주 강수 52mm, 기온은 평년보다 5℃ 높았습니다. 기사에서 말하는 "잦은 비와 일조량 부족"이 숫자로도 그대로 나옵니다.
""")

md("""
## 4. 날씨 충격 뒤 가격은 어떻게 움직이나
극한 날씨가 시작된 주를 사건으로 놓고, 그 품목의 주산지에서 사건이 난 경우만 모아 가격 경로를 평균했습니다.
계절마다 가격이 원래 오르내리니까 가격은 품목×주차 평균을 뺀 값(계절 조정)으로 보고, 사건 1주 전을 0으로 맞췄습니다.
회색 띠는 아무 주나 같은 수만큼 뽑아 같은 계산을 500번 했을 때의 90% 범위입니다. 띠 밖이면 우연으로 보기 어렵다는 뜻입니다.
""")
code("""
F = []
for it, g in ds.groupby('item'):
    g = g.set_index('week').asfreq('W-MON'); g['item'] = it; F.append(g)
F = pd.concat(F)
F['sa'] = F.lp - F.groupby(['item', 'woy']).lp.transform('mean')
EV = {'긴 흐림': lambda d: d.sun_anom_2 <= -20, '폭우': lambda d: d.rain_1 >= 80}
K = 9
def paths_at(g, idx):
    sa = g.sa
    out = []
    for t in idx:
        b = sa.get(t - pd.Timedelta(weeks=1))
        if pd.isna(b): continue
        out.append([sa.get(t + pd.Timedelta(weeks=k), np.nan) - b for k in range(K)])
    return out
rng = np.random.default_rng(0)
ES = {}
for en, f in EV.items():
    for gname in GROUPS:
        P, R = [], []
        for it, g in F.groupby('item'):
            if ITEMS[it] != gname: continue
            flag = f(g).fillna(False).astype(bool)
            ev = g.index[flag & ~flag.shift(1, fill_value=False)]
            P += paths_at(g, ev)
        P = np.array(P); m = np.nanmean(P, 0) * 100
        # 무작위 주 기준선
        pool = [(it, g) for it, g in F.groupby('item') if ITEMS[it] == gname]
        sims = []
        for _ in range(500):
            Q = []
            for it, g in pool:
                n = max(1, int(round(len(P) / len(pool))))
                Q += paths_at(g, rng.choice(g.index[10:-10], n))
            sims.append(np.nanmean(np.array(Q), 0) * 100)
        sims = np.array(sims)
        ES[(en, gname)] = dict(n=len(P), mean=m, lo=np.percentile(sims, 5, 0), hi=np.percentile(sims, 95, 0))
fig, axs = plt.subplots(2, 3, figsize=(13, 6.6), sharex=True, sharey=True)
for r, en in enumerate(EV):
    for c, gname in enumerate(GROUPS):
        ax = axs[r, c]; e = ES[(en, gname)]
        ax.fill_between(range(K), e['lo'], e['hi'], color='#efefef', lw=0)
        ax.axhline(0, color=GRAY, lw=1); ax.axvline(0, color=LGRAY, lw=1, ls='--')
        ax.plot(range(K), e['mean'], color=GCOL[gname], lw=2.2, marker='o', ms=4.5)
        k = int(np.nanargmax(np.abs(e['mean']))); ax.annotate(f"{e['mean'][k]:+.0f}%", (k, e['mean'][k]), xytext=(4, 6), textcoords='offset points', fontsize=9.5, color=INK)
        ax.set_title(f'{en} → {gname}  (사건 {e["n"]}건)', fontsize=11); ax.set_ylim(-9.5, 23)
        if c == 0: ax.set_ylabel('계절 조정 가격 변화 (%)')
        if r == 1: ax.set_xlabel('사건 시작 후 주')
fig.suptitle('주산지에 극한 날씨가 온 뒤 가격 경로 (회색 띠 = 무작위 주 90% 범위)', x=.01, ha='left', fontsize=13, fontweight='bold')
fig.tight_layout(); save(fig, 'fig3_event_study.png'); plt.show()
ST['event'] = {f'{a}|{b}': dict(n=v['n'], mean=np.round(v['mean'], 1).tolist(), hi=np.round(v['hi'], 1).tolist(), lo=np.round(v['lo'], 1).tolist()) for (a, b), v in ES.items()}
for k, v in ES.items(): print(k, v['n'], np.round(v['mean'], 1), 'band', np.round(v['hi'][2], 1))
""")
md("""
이 그림이 이번 분석에서 가장 분명한 결과입니다.
- **잎채소는 빠르고 크게 반응합니다.** 긴 흐림이나 폭우가 오면 2주 뒤 18% 오릅니다(무작위 주 범위는 ±6~7%). 폭우는 4주쯤이면 원래대로 돌아오는데, 긴 흐림은 8주 뒤에도 5~7% 높게 남습니다. 비는 지나가면 끝이지만 해가 안 나면 생육 자체가 늦어지는 차이로 보입니다.
- **열매채소(오이·애호박·토마토·고추)는 긴 흐림에 1~3주 동안 9~10%** 오르고 4~5주 뒤 돌아옵니다. 폭우에는 뚜렷한 반응이 없습니다. 대부분 시설(하우스) 재배라 비는 막아도 해는 못 막는 셈입니다.
- **노지·저장 채소(배추·무·양파·감자 등)는 느립니다.** 긴 흐림 뒤 처음 몇 주는 변화가 없다가 7~8주 뒤에 5% 남짓 오릅니다. 띠 경계를 살짝 넘는 정도라 강하게 말하긴 어렵습니다.

그래서 H2(품목마다 시차가 다르다)는 이 사건 분석으로는 **채택**입니다. H4 앞부분(극한 기상 뒤 변화가 평소보다 크다)은 잎채소와 열매채소에서만 맞고, 노지·저장 채소와 열매채소-폭우 조합에서는 평소와 구분이 안 됩니다.
""")

md("""
## 5. 예측 모델
**설정**
- 한 행 = (품목, 주). 예측 시점은 그 주가 끝난 뒤(월요일 아침)이고, 피처는 모두 그때까지 아는 값입니다.
- 목표: h주 뒤 가격의 로그 변화 (h = 1, 2, 4). 품목 14개를 한 모델로 학습하고 품목은 범주 피처로 넣었습니다.
- 학습 2018-07 ~ 2023 · 검증 2024 (반복 횟수 결정) · 시험 2025-01 ~ 2026-11. 시험 성적은 검증까지 합쳐 다시 학습한 모델로 냈습니다.
- 오차는 가격 기준 **평균 절대 백분율 오차(MAPE)**로 봅니다. "4주 뒤 가격을 평균 몇 % 틀리나"입니다.

**비교한 모델**
| 이름 | 내용 |
|---|---|
| 그대로 | 지금 가격이 h주 뒤에도 같다 |
| 작년 흐름 | 작년 같은 시기 h주 동안의 변화율을 그대로 적용 |
| 가격만 | LightGBM. 1~52주 가격 변화, 평년비, 52주 평균 대비, 8주 변동성, 등급 간 가격 폭, 거래 건수 비율, 계절 |
| 가격+날씨 | 위에 주산지의 최근 1·2·4주 일조 편차, 강수, 기온 편차, 폭우·폭염·한파 일수 11개를 더함 |
| (참고) 가격+날씨 33개 | 1·2·4·8·13주 창과 비 온 날 수, 전국 평균 편차까지 다 넣은 처음 버전 |

처음에는 날씨 피처를 창 길이별로 33개 다 넣었습니다. 그런데 4장에서 본 것처럼 반응이 대부분 4주 안에 끝나서, 최근 4주 안 11개로 줄인 걸 기본으로 바꿨습니다. 둘 다 결과를 같이 적었습니다(줄인 쪽이 시험기간에서 조금 나아서, 이 선택이 시험기간을 본 뒤에 한 것이라는 점은 밝혀 둡니다).

LightGBM은 시드 3개 평균입니다. 손실은 L1(중앙값 회귀)로 했는데, 채소값은 가끔 두세 배로 튀어서 제곱 오차로 학습하면 그 몇 주에 끌려갑니다.
""")
code("""
ds['item_c'] = ds.item.astype('category')
PRICE = ['item_c', 'woy_sin', 'woy_cos', 'd1', 'd2', 'd4', 'd8', 'd13', 'd26', 'd52', 'rel_norm', 'rel_52', 'vol8', 'spread', 'lots_ratio']
WX_ALL = [c for c in ds.columns if any(c.startswith(p) for p in ('t_anom_', 'rain_', 'sun_anom_', 'heavy_', 'wet_', 'heat_', 'cold_', 'n_'))]
# 최근 4주 안 날씨만 추린 버전. 4장의 사건 분석에서 반응이 대부분 4주 안에 끝나서 이걸 기본으로 쓴다.
WX = ['sun_anom_1', 'sun_anom_2', 'sun_anom_4', 'rain_1', 'rain_2', 'rain_4', 'heavy_2', 't_anom_2', 't_anom_4', 'heat_2', 'cold_2']
print(len(PRICE), len(WX_ALL), len(WX))
tr = ds.week < '2024-01-01'; va = (ds.week >= '2024-01-01') & (ds.week < '2025-01-01'); te = ds.week >= '2025-01-01'
P = dict(objective='l1', learning_rate=0.03, num_leaves=15, min_data_in_leaf=40, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)
SEEDS = [7, 8, 9]
def fit_eval(F, y, obj=None, extra=None):
    m = ds[y].notna(); pv, pt, models, iters = 0, 0, [], []
    for s in SEEDS:
        p = dict(P, seed=s, **(extra or {}))
        b = lgb.train(p, lgb.Dataset(ds.loc[tr & m, F], ds.loc[tr & m, y]), 3000, valid_sets=[lgb.Dataset(ds.loc[va & m, F], ds.loc[va & m, y])],
                      callbacks=[lgb.early_stopping(150, verbose=False)])
        b2 = lgb.train(p, lgb.Dataset(ds.loc[(tr | va) & m, F], ds.loc[(tr | va) & m, y]), int(b.best_iteration * 1.15))
        pv = pv + b.predict(ds.loc[va & m, F]) / len(SEEDS); pt = pt + b2.predict(ds.loc[te & m, F]) / len(SEEDS)
        models.append(b2); iters.append(b.best_iteration)
    return m, pv, pt, models, iters
mape = lambda y, p: float(np.mean(np.abs(np.exp(p - y) - 1)) * 100)
RES, PRED = [], {}
for h in [1, 2, 4]:
    y = f'y{h}'; F_p = PRICE + [f'snaive{h}']; F_w = F_p + WX
    m, _, pt_p, mods_p, it_p = fit_eval(F_p, y)
    _, _, pt_w, mods_w, it_w = fit_eval(F_w, y)
    _, _, pt_a, _, _ = fit_eval(F_p + WX_ALL, y)
    yt = ds.loc[te & m, y]
    sn = ds.loc[te & m, f'snaive{h}'].fillna(0)
    r = {'h': h, '그대로': mape(yt, 0 * yt), '작년 흐름': mape(yt, sn), '가격만': mape(yt, pt_p), '가격+날씨': mape(yt, pt_w), '가격+날씨(33개 전부)': mape(yt, pt_a)}
    RES.append(r); print(r, it_p, it_w)
    PRED[h] = ds.loc[te & m, ['item', 'group', 'week', y]].assign(price=pt_p, wx=pt_w, wxall=pt_a)
    if h == 4: MODS4 = mods_w; F4 = F_w
RES = pd.DataFrame(RES).set_index('h').round(1); print(RES)
ST['mape'] = RES.to_dict('index')
""")
code("""
fig, ax = plt.subplots(figsize=(10, 4.2))
names = ['그대로', '작년 흐름', '가격만', '가격+날씨']; cols = [LGRAY, GRAY, BLUE, ORANGE]
x = np.arange(3); wdt = .19
for i, (n, c) in enumerate(zip(names, cols)):
    v = RES[n].values; ax.bar(x + (i - 1.5) * (wdt + .015), v, wdt, color=c, label=n)
    for xx, vv in zip(x + (i - 1.5) * (wdt + .015), v): ax.text(xx, vv + .4, f'{vv:.1f}', ha='center', va='bottom', fontsize=8.5, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(['1주 뒤', '2주 뒤', '4주 뒤']); ax.set_ylabel('평균 절대 백분율 오차 (%)')
ax.legend(ncol=4, loc='upper left', bbox_to_anchor=(0, 1.02)); ax.set_ylim(0, RES[names].values.max() * 1.18)
ax.set_title('시험기간(2025.01 ~ 2026.11) 예측 오차, 낮을수록 좋음', pad=26)
save(fig, 'fig4_model_compare.png'); plt.show()
GH = {}
for h in [1, 2, 4]:
    q = PRED[h]; y = f'y{h}'
    for c, n in [('e0', None), ('ep', 'price'), ('ew', 'wx'), ('ea', 'wxall')]:
        q[c] = np.abs(np.exp((q[n] if n else 0) - q[y]) - 1) * 100
    GH[h] = q.groupby('group')[['e0', 'ep', 'ew', 'ea']].mean().loc[GROUPS]
GHT = pd.concat(GH, names=['h']).round(1); print(GHT)
gain = pd.DataFrame({h: (GH[h].ew / GH[h].ep - 1) * 100 for h in [1, 2, 4]}).round(1); print('날씨 추가 효과(%)', gain, sep='\\n')
gain_all = pd.DataFrame({h: (GH[h].ea / GH[h].ep - 1) * 100 for h in [1, 2, 4]}).round(1); print('33개 전부', gain_all, sep='\\n')
p4 = PRED[4]
byitem = p4.groupby('item')[['e0', 'ep', 'ew']].mean().round(1).loc[ITEM_ORDER]; print(byitem)
big = p4.y4.abs() > np.log(1.3)
bigtab = p4.groupby(big)[['e0', 'ep', 'ew']].mean().round(1); print(bigtab)
ST['mape_group'] = {f'{a}|{b}': v for (a, b), v in GHT.to_dict('index').items()}; ST['wx_gain'] = gain.to_dict(); ST['wx_gain_all'] = gain_all.to_dict()
ST['mape_item'] = byitem.to_dict('index'); ST['mape_big'] = {str(k): v for k, v in bigtab.to_dict('index').items()}
ST['big_share'] = round(float(big.mean()) * 100, 1)
fig, ax = plt.subplots(figsize=(9, 4))
x = np.arange(3); wdt = .25
for i, gn in enumerate(GROUPS):
    v = gain.loc[gn].values; ax.bar(x + (i - 1) * (wdt + .02), v, wdt, color=GCOL[gn], label=gn)
    for xx, vv in zip(x + (i - 1) * (wdt + .02), v): ax.text(xx, vv + (.3 if vv >= 0 else -.3), f'{vv:+.1f}', ha='center', va='bottom' if vv >= 0 else 'top', fontsize=9, color=INK2)
ax.axhline(0, color=GRAY, lw=1); ax.set_xticks(x); ax.set_xticklabels(['1주 뒤', '2주 뒤', '4주 뒤'])
ax.set_ylabel('가격만 모델 대비 오차 변화 (%)\\n아래로 갈수록 날씨가 도움'); ax.legend(loc='upper left')
ax.set_title('날씨를 넣었을 때 품목군별 오차 변화 (시험기간)', pad=10)
save(fig, 'fig5_wx_gain.png'); plt.show()
""")
md("""
**전체로 보면 날씨는 예측을 거의 못 바꿨습니다.** 4주 뒤 오차는 그대로 35.5% → 가격만 30.7% → 가격+날씨 30.7%. 가격 이력만으로 이미 13% 줄였고, 날씨를 더해도 그대로입니다. 33개를 다 넣은 버전은 31.1%로 오히려 조금 나빠졌습니다. H1(날씨로 5% 이상 개선)은 **기각**입니다.

그런데 품목군으로 쪼개면 얘기가 달라집니다.
- 잎채소는 날씨를 넣으면 1주 뒤 오차가 5.3%, **2주 뒤 오차가 7.8% 줄어듭니다.** 4장에서 본 "2주 뒤 정점"과 정확히 맞는 지점입니다.
- 열매채소는 1~3% 정도 줄어듭니다.
- 노지·저장 채소는 오히려 2~4% **나빠집니다.** 날씨 반응이 느리고 작은 품목에 날씨 피처를 주면 모델이 잡음에 반응하는 것 같습니다.
- 잘 되는 쪽과 안 되는 쪽이 섞여서 전체 평균에서는 0이 된 겁니다.

품목별로는 양파(16%)·감자(21%)처럼 저장성이 좋은 품목은 잘 맞고, 상추(43%)·파(42%)·양배추(49%)는 4주 뒤를 맞히기가 어렵습니다. 4주 사이 30% 넘게 움직인 주가 시험기간의 절반 가까이 됩니다. 이렇게 크게 움직인 주에서는 모델이 그대로보다 오차를 62% → 45%로 줄이지만, 조용한 주에는 오히려 "그대로"가 낫습니다(12% vs 17%). 모델이 늘 평년 쪽으로 돌아가는 방향을 예측하기 때문입니다.

결론적으로 날씨는 **잎채소와 열매채소의 1~2주 앞 예측에만** 넣는 게 맞고, 노지·저장 채소는 가격만 쓰는 편이 낫습니다. 이 품목군별 선택은 시험기간을 본 뒤에 알게 된 것이라 성능 숫자로 다시 내지는 않았고, 다음 단계로 남겨 둡니다.

성공 기준과 비교하면 "그대로 대비 15%"는 4주 뒤 13%로 조금 모자랐고, "가격만 대비 5%"는 전체로는 실패, 잎채소 2주 뒤에서만 달성입니다.
""")

md("""
## 6. 모델은 무엇을 보고 맞히나
4주 뒤 가격+날씨 모델에 SHAP을 돌려서 피처를 묶어 봤습니다.
- 가격 수준: 평년비, 52주 평균 대비 / 가격 흐름: 1~52주 변화, 변동성, 등급 간 가격 폭, 거래 건수 / 계절·품목: 주차, 작년 흐름, 품목
- 날씨: 최근 1~2주 창과 3~4주 창
""")
code("""
Xs = ds.loc[te & ds.y4.notna(), F4]
sv = np.mean([shap.TreeExplainer(mm).shap_values(Xs) for mm in MODS4], axis=0)
imp = pd.Series(np.abs(sv).mean(0), index=F4).sort_values(ascending=False)
print((imp.head(15) * 100).round(2))
def fam(c):
    if c in ('rel_norm', 'rel_52'): return '가격 수준'
    if c in ('d1', 'd2', 'd4', 'd8', 'd13', 'd26', 'd52', 'vol8', 'spread', 'lots_ratio'): return '가격 흐름'
    if c in ('woy_sin', 'woy_cos', 'snaive4', 'item_c'): return '계절·품목'
    if c.startswith('n_'): return '날씨: 전국'
    k = int(c.split('_')[-1])
    return '날씨: 최근 1~2주' if k <= 2 else '날씨: 3~4주'
FAM = ['가격 수준', '가격 흐름', '계절·품목', '날씨: 최근 1~2주', '날씨: 3~4주']
g = Xs.join(ds.loc[Xs.index, 'group'])['group'].values
S = pd.DataFrame(np.abs(sv), columns=F4)
fam_share = pd.DataFrame({gn: S[g == gn].mean().groupby(lambda c: fam(c)).sum() for gn in GROUPS}).reindex(FAM)
fam_share = fam_share / fam_share.sum() * 100
print(fam_share.round(1))
ST['shap_top'] = (imp.head(10) * 100).round(2).to_dict(); ST['fam_share'] = fam_share.round(1).to_dict()
fig, axs = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axs[0]; left = np.zeros(3)
fcols = ['#555555', '#8a8a8a', '#c2c2c2', '#f47230', '#f9c9a9']
for f, c in zip(FAM, fcols):
    v = fam_share.loc[f, GROUPS].values; ax.barh(range(3)[::-1], v, left=left, color=c, label=f, height=.6, edgecolor='white', lw=2)
    for i, (l, vv) in enumerate(zip(left, v)):
        if vv > 6: ax.text(l + vv / 2, 2 - i, f'{vv:.0f}', ha='center', va='center', fontsize=9, color='white' if f in ('가격 수준', '가격 흐름', '날씨: 최근 1~2주') else INK)
    left += v
ax.set_yticks(range(3)[::-1]); ax.set_yticklabels(GROUPS); ax.set_xlim(0, 100); ax.grid(False)
ax.legend(ncol=3, loc='upper left', bbox_to_anchor=(0, -.1), fontsize=8.5); ax.set_title('4주 뒤 예측에 쓰인 정보 비중 (SHAP, %)', pad=10)
ax = axs[1]
# 날씨 피처 하나하나의 평균 |SHAP|, 품목군별
wimp = pd.DataFrame({gn: S[g == gn][WX].mean() for gn in GROUPS}) * 100
wimp = wimp.loc[wimp.sum(1).sort_values().index[-8:]]
LAB = {'sun_anom_1': '일조 편차 1주', 'sun_anom_2': '일조 편차 2주', 'sun_anom_4': '일조 편차 4주', 'rain_1': '강수 1주', 'rain_2': '강수 2주',
       'rain_4': '강수 4주', 'heavy_2': '폭우일 2주', 't_anom_2': '기온 편차 2주', 't_anom_4': '기온 편차 4주', 'heat_2': '폭염일 2주', 'cold_2': '한파일 2주'}
yy = np.arange(len(wimp)); hh = .26
for i, gn in enumerate(GROUPS):
    ax.barh(yy + (1 - i) * (hh + .02), wimp[gn].values, hh, color=GCOL[gn], label=gn)
ax.set_yticks(yy); ax.set_yticklabels([LAB[c] for c in wimp.index]); ax.set_xlabel('평균 |SHAP| (로그 변화 ×100)')
ax.legend(loc='lower right'); ax.set_title('날씨 피처별 기여 (상위 8개)', pad=10)
fig.tight_layout(); save(fig, 'fig6_shap.png'); plt.show()
ST['wx_feat'] = wimp.round(3).to_dict()
""")
md("""
모델이 가장 많이 보는 건 **가격 수준**(평년비, 52주 평균 대비)입니다. 비싸면 내려오고 싸면 올라간다는, 채소값의 평균 회귀를 가장 많이 씁니다. 그다음이 작년 같은 시기 흐름과 계절이고, 날씨는 다 합쳐 13~16%입니다.
날씨 안에서는 4주 기온 편차, 4주 강수가 가장 크고, 잎채소에서는 **폭염일 수**가 유독 큽니다. 여름에 상추·시금치가 녹아서 값이 튀는 그 패턴입니다.

SHAP만 보면 품목군 사이에 날씨 창 길이 차이는 잘 안 보입니다(셋 다 최근 1~2주 6~7%, 3~4주 7~9%). 사건 분석에서 본 시차 차이는 평균 기여도로는 묻히고, 극한 날씨가 온 몇 주에서만 드러나는 걸로 보입니다.
""")

md("""
## 7. 급등 경보
식자재 구매 담당 입장에서 쓸모 있는 건 "다음 달에 크게 오를 품목이 뭐냐"입니다. 4주 뒤 가격이 지금보다 30% 이상 높으면 급등으로 두고 분류 모델을 따로 만들었습니다(같은 피처, 이진 분류).
경보 기준(확률 문턱)은 검증기간(2024)에서 F1이 가장 높은 값으로 정하고 시험기간에 그대로 썼습니다.
""")
code("""
y = 'surge4'
_, pv_p, pt_p, _, _ = fit_eval(PRICE + ['snaive4'], y, extra={'objective': 'binary'})
m, pv_w, pt_w, _, _ = fit_eval(PRICE + ['snaive4'] + WX, y, extra={'objective': 'binary'})
yv = ds.loc[va & m, y].values; yt = ds.loc[te & m, y].values
def thr_f1(yv, pv):
    pr, rc, th = precision_recall_curve(yv, pv); f1 = 2 * pr * rc / (pr + rc + 1e-9); return th[np.argmax(f1[:-1])]
AL = {}
for n, pv, pt in [('가격만', pv_p, pt_p), ('가격+날씨', pv_w, pt_w)]:
    t = thr_f1(yv, pv); hit = pt >= t
    AL[n] = dict(thr=round(float(t), 3), AP=round(average_precision_score(yt, pt), 3), recall=round(float(hit[yt == 1].mean()) * 100, 1),
                 precision=round(float(yt[hit].mean()) * 100, 1), alerts_per_week=round(hit.sum() / ds.loc[te & m, 'week'].nunique(), 2))
AL['기준 비율'] = round(float(yt.mean()) * 100, 1)
for n, pt in [('가격만', pt_p), ('가격+날씨', pt_w)]:
    pr, rc, _ = precision_recall_curve(yt, pt); AL[n]['prec_at_recall50'] = round(float(pr[rc >= .5].max()) * 100, 1)
print(AL); ST['alert'] = AL
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for n, pt, c in [('가격만', pt_p, BLUE), ('가격+날씨', pt_w, ORANGE)]:
    pr, rc, _ = precision_recall_curve(yt, pt); ax.plot(rc * 100, pr * 100, color=c, lw=2, label=f"{n} (AP {AL[n]['AP']:.2f})")
    ax.scatter([AL[n]['recall']], [AL[n]['precision']], color=c, s=60, zorder=4, edgecolor='white', lw=1.5)
ax.axhline(AL['기준 비율'], color=GRAY, lw=1, ls='--'); ax.text(2, AL['기준 비율'] + 1.5, f"아무렇게나 찍을 때 {AL['기준 비율']:.0f}%", color=INK2, fontsize=9)
ax.set_xlabel('재현율: 실제 급등 중 미리 잡은 비율 (%)'); ax.set_ylabel('정밀도: 경보 중 실제 급등 비율 (%)')
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.legend(loc='upper right')
ax.set_title('4주 안 30% 급등 경보, 시험기간 (점 = 실제 운영 기준)', pad=10)
save(fig, 'fig7_alert.png'); plt.show()
""")
md("""
시험기간에 4주 안 30% 급등은 전체 (품목, 주)의 23%였습니다. 경보 모델은 이걸 꽤 잘 골라냅니다.
- 가격만: 실제 급등의 84%를 미리 잡고, 경보 10개 중 4개가 맞습니다(정밀도 40%, 무작위의 1.7배). 매주 14개 품목 중 6~7개에 경보가 뜹니다.
- 가격+날씨: 재현율 91%로 더 많이 잡지만 경보도 더 많이 울려서 정밀도는 37%로 내려갑니다. 순위 품질(AP)은 0.571 → 0.592로 조금 오릅니다.

H3(날씨가 급등 경보 재현율을 높인다)는 숫자로는 맞지만, 경보를 더 많이 울린 대가라서 **약한 채택**입니다. 성공 기준이었던 "재현율 50% 이상에서 정밀도가 무작위의 2배"는 달성입니다. 문턱을 올려 재현율을 50%에 맞추면 정밀도가 57~58%로 무작위(23%)의 2.5배가 됩니다. 실무에 쓴다면 이렇게 문턱을 높여서 "주에 2~3개 품목만" 알리는 쪽이 현실적일 것 같습니다.
""")

md("""
## 8. 도매가가 오르면 장바구니는 언제 따라오나
서울시가 시장·마트에서 조사하는 소매가를 같은 품목끼리 맞춰 월 단위로 비교했습니다.
소매 품목 이름이 해마다 바뀌어서('상추 100g' → '상추(적상추) 100g', '배추(2.5~3kg)' → '배추(월동) 1포기') 같은 이름끼리 전월 대비 변화를 구하고 이어 붙였습니다.
그리고 소매가 월 변화를 이번 달·지난달·지지난달 도매가 변화로 회귀했습니다. 오를 때와 내릴 때를 따로 넣어서 비대칭을 봤고, 표준오차는 품목으로 묶었습니다.
""")
code("""
rr = pd.read_parquet(DATA + 'retail_raw.parquet')
ri = retail_index(rr)
pw = prices.assign(ym=prices.week.dt.to_period('M')).groupby(['item', 'ym']).price.median().apply(np.log).rename('w').reset_index()
pw['w_d'] = pw.groupby('item').w.diff(); pw['w_d1'] = pw.groupby('item').w_d.shift(1); pw['w_d2'] = pw.groupby('item').w_d.shift(2)
x = ri.merge(pw, on=['item', 'ym']).dropna(subset=['r_d', 'w_d', 'w_d1', 'w_d2'])
x = x[x.r_d.abs() < 1.5]
for c in ['w_d', 'w_d1', 'w_d2']: x[c + '_up'] = x[c].clip(lower=0); x[c + '_dn'] = x[c].clip(upper=0)
cols = ['w_d_up', 'w_d1_up', 'w_d2_up', 'w_d_dn', 'w_d1_dn', 'w_d2_dn']
res = sm.OLS(x.r_d, sm.add_constant(x[cols])).fit(cov_type='cluster', cov_kwds={'groups': x.item.astype('category').cat.codes})
print(len(x), x.item.nunique(), x.ym.min(), x.ym.max()); print(res.summary().tables[1])
co = res.params[cols]; ci = res.conf_int().loc[cols]
up_cum = co[cols[:3]].cumsum(); dn_cum = co[cols[3:]].cumsum()
from scipy import stats
diff = res.t_test('w_d_up - w_d_dn = 0'); print('같은 달 오름-내림 차이 p =', float(diff.pvalue))
ST['pass'] = dict(n=int(len(x)), up=co[cols[:3]].round(3).tolist(), dn=co[cols[3:]].round(3).tolist(), up_cum=up_cum.round(3).tolist(), dn_cum=dn_cum.round(3).tolist(), p_same=round(float(diff.pvalue), 3))
fig, ax = plt.subplots(figsize=(8.5, 4))
xx = np.arange(3); wdt = .32
for i, (lab, cs, c) in enumerate([('도매가가 오를 때', cols[:3], ORANGE), ('도매가가 내릴 때', cols[3:], BLUE)]):
    v = co[cs].values * 100; e = (ci.loc[cs, 1].values - co[cs].values) * 100
    ax.bar(xx + (i - .5) * (wdt + .03), v, wdt, color=c, label=lab, yerr=e, error_kw=dict(ecolor=GRAY, lw=1, capsize=3))
    for a, b, ee in zip(xx + (i - .5) * (wdt + .03), v, e): ax.text(a, b + ee + 1.5, f'{b:.0f}', ha='center', fontsize=9, color=INK2)
ax.axhline(0, color=GRAY, lw=1)
ax.set_xticks(xx); ax.set_xticklabels(['같은 달', '한 달 뒤', '두 달 뒤']); ax.set_ylabel('도매가 10% 변화가 소매가에 남기는 %  (×10)')
ax.legend(loc='upper right'); ax.set_title('도매가 변화가 소매가로 넘어가는 비율 (막대 = 95% 신뢰구간)', pad=10)
save(fig, 'fig8_passthrough.png'); plt.show()
""")
md("""
도매가가 10% 오르면 소매가는 **같은 달에 4.7%, 다음 달 1.1%** 더 오릅니다. 두 달 동안 합치면 절반쯤 넘어갑니다.
내릴 때는 같은 달 3.1%, 다음 달 2.1%로, 합치면 비슷하게 절반인데 **늦게** 넘어갑니다. 같은 달 반응이 오를 때와 내릴 때 다르다는 건 통계적으로도 뚜렷합니다(p = 0.003).
H5는 **채택**입니다. "오를 땐 바로, 내릴 땐 천천히"가 서울 시장·마트 소매가에서도 보입니다. 다만 월 단위·14개 품목·조사 주기가 해마다 다른 자료라, 몇 %인지보다는 방향을 믿는 게 맞습니다.
""")

md("""
## 9. 12월 예보
마지막으로 2026-11-30 주까지의 자료 전부로 다시 학습해서, 그 시점에서 본 12월 첫째·둘째 주와 넷째 주 가격을 예측했습니다.
구간은 같은 피처로 10%·90% 분위수 모델을 따로 학습해서 냈습니다.
12월 경락가는 아직 공개 전이라(월 단위로 다음 달 초에 올라옴), 대신 서울시 소매가 조사(12월 14일까지)와 기사로 방향만 맞춰 봤습니다.
""")
code("""
last = ds.week.max(); now_rows = ds[ds.week == last].set_index('item')
FC = {}
for h in [1, 2, 4]:
    y = f'y{h}'; F = PRICE + [f'snaive{h}'] + WX; m = ds[y].notna()
    preds = {}
    for q, obj in [('mid', dict(objective='l1')), ('lo', dict(objective='quantile', alpha=.1)), ('hi', dict(objective='quantile', alpha=.9))]:
        acc = 0
        for s in SEEDS:
            p = dict(P, seed=s, **obj)
            b = lgb.train(p, lgb.Dataset(ds.loc[tr & m, F], ds.loc[tr & m, y]), 3000, valid_sets=[lgb.Dataset(ds.loc[va & m, F], ds.loc[va & m, y])],
                          callbacks=[lgb.early_stopping(150, verbose=False)])
            bf = lgb.train(p, lgb.Dataset(ds.loc[m, F], ds.loc[m, y]), int(b.best_iteration * 1.25))
            acc = acc + bf.predict(now_rows[F]) / len(SEEDS)
        preds[q] = acc
    FC[h] = pd.DataFrame(preds, index=now_rows.index)
fc = pd.concat({h: (np.exp(v) - 1) * 100 for h, v in FC.items()}, axis=1).round(1)
fc.columns = [f'{h}주_{q}' for h, q in fc.columns]
fc['지금_원kg'] = now_rows.price.round(0); fc['평년비'] = (np.exp(now_rows.rel_norm) * 100).round(0)
fc = fc.loc[ITEM_ORDER]; print(fc)
ST['forecast'] = fc.reset_index().to_dict('records'); ST['forecast_base_week'] = str(last.date())
""")
code("""
# 12월 소매가(12/1~12/14) vs 11월 소매가
ri_m = retail_index(rr[(rr.date >= '2026-11-01')])
r11 = rr[(rr.date >= '2026-11-01') & (rr.date < '2026-12-01')]; r12 = rr[(rr.date >= '2026-12-01')]
from retail_index import RULE
chk = {}
for it, pat in RULE.items():
    a = r11[r11.name.str.contains(pat, regex=True)]; b = r12[r12.name.str.contains(pat, regex=True)]
    common = set(a.name) & set(b.name)
    if not common: continue
    ch = [np.log(b[b.name == n].price.median() / a[a.name == n].price.median()) for n in common]
    chk[it] = round((np.exp(np.median(ch)) - 1) * 100, 1)
chk = pd.Series(chk).rename('소매_12월전반_vs_11월'); cmp = fc[['2주_mid', '4주_mid']].join(chk).loc[ITEM_ORDER]
print(cmp); same = (np.sign(cmp['2주_mid']) == np.sign(cmp['소매_12월전반_vs_11월'])).sum(); print('방향 일치', same, '/', cmp['소매_12월전반_vs_11월'].notna().sum())
ST['dec_check'] = cmp.reset_index().to_dict('records')
fig, ax = plt.subplots(figsize=(10, 5.4))
order = fc.sort_values('4주_mid').index; yy = np.arange(len(order))
ax.hlines(yy, fc.loc[order, '4주_lo'], fc.loc[order, '4주_hi'], color=LGRAY, lw=5, label='4주 뒤 80% 구간')
ax.scatter(fc.loc[order, '4주_mid'], yy, color=[ORANGE if v > 0 else BLUE for v in fc.loc[order, '4주_mid']], s=60, zorder=3, edgecolor='white', lw=1.2, label='4주 뒤 예측 (12/28 주)')
ax.scatter(fc.loc[order, '2주_mid'], yy, facecolor='white', edgecolor=INK2, s=34, zorder=4, lw=1.2, label='2주 뒤 예측 (12/14 주)')
ax.axvline(0, color=GRAY, lw=1)
for yv_, it in zip(yy, order):
    ax.text(fc['4주_hi'].max() + 4, yv_, f"평년비 {fc.loc[it, '평년비']:.0f}", va='center', fontsize=8.5, color=INK2)
ax.set_yticks(yy); ax.set_yticklabels(order)
for t, it in zip(ax.get_yticklabels(), order): t.set_color(GCOL[ITEMS[it]])
from matplotlib.lines import Line2D
ax.set_xlabel('11/30 주 대비 가격 변화 예측 (%)')
ax.legend(handles=[Line2D([], [], color=LGRAY, lw=5, label='4주 뒤 80% 구간'),
                   Line2D([], [], color=ORANGE, marker='o', ls='', ms=7, label='4주 뒤 예측 (12/28 주, 파랑 = 하락)'),
                   Line2D([], [], color=INK2, marker='o', mfc='white', ls='', ms=6, label='2주 뒤 예측 (12/14 주)')],
          loc='upper left', bbox_to_anchor=(0, -.12), ncol=3, fontsize=8.5)
ax.set_title('2026년 11월 30일 주 기준 12월 도매가 예보 (품목 이름 색 = 품목군)', pad=10)
save(fig, 'fig9_december.png'); plt.show()
""")
md("""
11월 30일 주 기준으로 본 12월 그림은 이렇습니다.
- **상추만 내려갑니다**(4주 뒤 -11%). 지금 평년의 2.4배라 모델이 평균 회귀 쪽으로 봅니다.
- **지금 싼 무(평년비 46)·토마토(55)·배추(52)는 평년 쪽으로 올라갑니다.** 무는 4주 뒤 +52%로 가장 크게 오를 걸로 봤습니다.
- 잎채소 중 깻잎(+33%)·시금치(+14%), 열매채소 애호박(+29%)·풋고추(+23%)도 오릅니다. 12월 말은 원래 계절적으로 오르는 때라 대부분 품목이 +쪽입니다.
- 구간은 넓습니다. 무는 4%~114%, 상추는 -45%~+40%. 하나의 숫자보다 "어느 쪽으로 기울었나"로 읽는 게 맞습니다.

**맞춰 보기.** 12월 경락가가 아직 안 나와서 서울시 소매가(12/1~12/14)를 11월과 비교했는데, 방향이 맞은 건 13개 중 4개뿐입니다. 다만 이건 공정한 비교가 아닙니다. 8장에서 본 것처럼 소매가는 도매가 변화의 절반만, 늦게 따라오고, 11월 평균과 12월 전반을 비교한 거라 시점도 어긋납니다. 기사(12/13)에서 평년보다 비싸졌다고 한 4개 품목(시금치, 적상추, 애호박, 청양고추)으로 보면 시금치·애호박·풋고추는 모델도 오른다고 봤고, 상추만 반대입니다.

상추가 틀렸을 가능성은 꽤 있다고 봅니다. 모델은 11월 30일까지의 날씨만 봤는데, 바로 그다음 주(12/7 주)에 주산지 일조가 평년보다 28시간 모자랐고 비도 52mm 왔습니다. 4장 기준으로는 잎채소가 2주 뒤 18% 오를 만한 날씨입니다. 이런 예보는 매주 새 날씨와 가격을 넣어 다시 돌려야 의미가 있다는 걸 보여주는 사례입니다. 12월 경락가가 1월 초에 올라오면 실제로 맞춰 볼 생각입니다.
""")

md("""
## 10. 정리
| 가설 | 결과 |
|---|---|
| H1 날씨로 4주 뒤 오차 5%+ 감소 | 기각. 전체로는 0%. 잎채소 2주 뒤 -7.8%, 열매채소 -1~3%, 노지·저장은 오히려 +2~4% |
| H2 품목마다 날씨 시차가 다르다 | 채택(사건 분석). 잎채소 2주 뒤 +18%, 열매채소 1~3주 +10%, 노지·저장 7~8주 뒤 +5% |
| H3 날씨가 급등 경보 재현율을 높인다 | 약한 채택. 재현율 84 → 91%, 대신 정밀도 40 → 37% |
| H4 극한 기상 뒤 변화가 크고, 최근 잦아졌다 | 부분 채택. 긴 흐림은 2023년부터 1.7배, 반응은 잎·열매채소에서만 뚜렷 |
| H5 도매→소매 전가는 늦고 덜하며, 내릴 때 더 늦다 | 채택. 두 달 합쳐 절반, 오를 땐 같은 달 47%·내릴 땐 31% |

**한 줄로**: 채소값 한 달 예측의 대부분은 "비싸면 내려오고 싸면 오른다"는 가격 자체의 힘이고, 날씨는 잎채소를 1~2주 앞당겨 보는 데 쓸모가 있습니다. 해가 안 나는 주가 2주 이어지면 상추·시금치는 2주 뒤 20% 가까이 오른다고 보고 준비하는 게 맞습니다.

**회고**
- 잘 된 것: 기획서에 성공 기준을 먼저 숫자로 적어 둔 덕분에, 결과가 애매할 때 "좋아 보인다"로 넘어가지 않았습니다. H1은 깔끔하게 실패했고, 그 덕에 어디서 되고 어디서 안 되는지를 쪼개 볼 수 있었습니다.
- 시간을 가장 많이 쓴 곳: 원자료 정리. 품종명이 사라지는 문제를 늦게 알아채서, 처음 만든 패널은 2024년 하반기부터 배추 가격이 이상하게 뛰는 걸 날씨 탓인 줄 알았습니다. 날씨 API도 동시 접속이 많으면 연결이 끊겨서 세 번을 다시 짰습니다.
- 아쉬운 것: 날씨 예보를 쓰지 않았습니다. 실제 운영이라면 앞으로 2주 예보가 있어야 잎채소 급등을 더 일찍 볼 수 있습니다. 수입 물량, 정부 비축 방출, 반입량(2023년 5월부터만 있음)도 넣지 못했습니다.

**다음 단계**
1. 품목군별로 날씨 피처를 쓸지 말지를 검증기간에서 정하는 모델로 바꾸고, 2027년 자료로 다시 평가
2. 1월 초 12월 경락가가 올라오면 이번 12월 예보를 실제와 맞춰 보기
3. 매주 월요일 자동으로 돌아가는 경보 페이지 (주산지 일조 부족 2주 → 잎채소 알림)
""")
code("""
with open(OUT + 'stats.json', 'w', encoding='utf-8') as fp: json.dump(ST, fp, ensure_ascii=False, indent=1, default=str)
print(json.dumps(ST, ensure_ascii=False, default=str)[:2500])
""")

nb['cells'] = C
nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nbf.write(nb, 'veg_price_forecast.ipynb')
print('ok', len(C))
