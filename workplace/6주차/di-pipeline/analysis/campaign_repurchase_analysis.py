"""마케팅팀장 질문: "N월 첫구매 고객이 전월 고객보다 재구매를 덜 하나? 왜? 캠페인을 계속할까?"

공식 정의(input/context.md)를 따른다. 원본 CSV는 읽기만 한다.
매달 다시 돌릴 수 있게 대상 월을 인자로 받는다.

사용: python analysis/campaign_repurchase_analysis.py [대상월 YYYY-MM] [데이터폴더]
      대상월을 생략하면 30일 관찰이 끝난 가장 최근 코호트를 쓴다.
"""
import math
import sys

import pandas as pd

D = sys.argv[2] if len(sys.argv) > 2 else "input/data"
DATA_END = pd.Timestamp("2026-10-31 23:59:59")  # context.md: 데이터 기간 마지막 날
WINDOW = pd.Timedelta(days=30)

# ---------- 데이터 ----------
o = pd.read_csv(f"{D}/orders.csv", parse_dates=["order_ts"])
it = pd.read_csv(f"{D}/order_items.csv")
cu = pd.read_csv(f"{D}/customers.csv")
mem = pd.read_csv(f"{D}/members.csv").set_index("member_id")

o = o.merge(cu, on="customer_id", how="left")
o["amount"] = o.order_id.map((it.qty * it.unit_price).groupby(it.order_id).sum()).fillna(0)

# 유효 주문 (공식 정의 ①②③)
cv = o.order_id.str.startswith("C")
offset = set(o.loc[cv, "ref_order_id"].dropna())
v = o[~((o.status == "canceled") | cv | o.order_id.isin(offset))].sort_values("order_ts").copy()

# 첫 유효 주문 → 코호트
first = v.groupby("member_id").first()[["order_id", "order_ts", "campaign_code", "amount"]]
first.columns = ["first_order", "t0", "first_camp", "first_amount"]
first["cohort"] = first.t0.dt.strftime("%Y-%m")
first["campaign"] = first.first_camp.fillna("없음")
first["obs_done"] = first.t0 + WINDOW <= DATA_END
first = first.join(mem.signup_channel)

# 30일 안의 재구매 (첫 주문 시각 < t <= 첫 주문 + 30일)
x = v.join(first[["t0"]], on="member_id")
rep = x[(x.order_ts > x.t0) & (x.order_ts <= x.t0 + WINDOW)]
first["re30"] = first.index.isin(rep.member_id)
first["re30_amount"] = rep.groupby("member_id").amount.sum().reindex(first.index).fillna(0)
first["re30_orders"] = rep.groupby("member_id").size().reindex(first.index).fillna(0)

# 쿠폰 할인액: FALL_FIRST 가격은 정가의 80% (쿠폰 주문 2,658줄 전부에서 확인) → 할인액 = 판매가 × 0.25
camp_lines = it.merge(o[["order_id", "campaign_code"]], on="order_id")
camp_lines = camp_lines[camp_lines.campaign_code.notna() & camp_lines.order_id.isin(v.order_id)]
discount = (camp_lines.qty * camp_lines.unit_price * 0.25).groupby(camp_lines.order_id).sum()
first["first_discount"] = first.first_order.map(discount).fillna(0)

# ---------- 대상 월 ----------
comparable = first.groupby("cohort").obs_done.all()
target = sys.argv[1] if len(sys.argv) > 1 else comparable[comparable].index.max()
prev = (pd.Period(target) - 1).strftime("%Y-%m")
T, P = first[first.cohort == target], first[first.cohort == prev]


def ztest(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    z = (k1 / n1 - k2 / n2) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    d = k1 / n1 - k2 / n2
    se = math.sqrt(k1 / n1 * (1 - k1 / n1) / n1 + k2 / n2 * (1 - k2 / n2) / n2)
    return d, d - 1.96 * se, d + 1.96 * se, math.erfc(abs(z) / math.sqrt(2))


def rate_tbl(g):
    t = g.re30.agg(["size", "sum", "mean"]).rename(columns={"size": "고객", "sum": "재구매", "mean": "재구매율"})
    t["재구매율"] = (t["재구매율"] * 100).round(1)
    return t


print(f"대상 {target} vs 전월 {prev} | 데이터 끝 {DATA_END.date()} | 유효 주문 {len(v):,}건 | 첫구매 고객 {len(first):,}명")

print("\n[1] 코호트별 30일 재구매율")
t = rate_tbl(first.groupby("cohort"))
t["비교"] = comparable.map({True: "O", False: "제외(관찰 미완료)"})
print(t.to_string())

print(f"\n[2] {target} vs {prev}")
for name, a, b in [("전체", T, P), ("쿠폰 없음 vs 전월", T[T.campaign == "없음"], P)]:
    d, lo, hi, p = ztest(a.re30.sum(), len(a), b.re30.sum(), len(b))
    print(f"  {name}: {a.re30.mean():.1%} vs {b.re30.mean():.1%}  차이 {d*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]  p={p:.2g}")

print(f"\n[3] 왜? {target} 코호트 = 가입 채널 x 첫 주문 캠페인")
print(rate_tbl(T.groupby(["signup_channel", "campaign"])).to_string())
print(f"\n    {prev} 코호트 가입 채널별")
print(rate_tbl(P.groupby("signup_channel")).to_string())

# 구성(mix) 효과: 대상 월 채널별 재구매율을 전월 채널 구성으로 다시 가중
rT = T.groupby("signup_channel").re30.mean()
wP = P.signup_channel.value_counts(normalize=True)
wT = T.signup_channel.value_counts(normalize=True)
print(f"\n    채널 구성: {prev} {dict((wP*100).round(1))} → {target} {dict((wT*100).round(1))}")
print(f"    {target} 채널별 재구매율을 {prev} 채널 구성으로 가중하면: {(rT * wP).sum():.1%} (실제 {T.re30.mean():.1%}, {prev} {P.re30.mean():.1%})")

sa = T[T.signup_channel == "social_ad"]
if sa.campaign.nunique() > 1:
    a, b = sa[sa.campaign != "없음"], sa[sa.campaign == "없음"]
    d, lo, hi, p = ztest(a.re30.sum(), len(a), b.re30.sum(), len(b))
    print(f"    social_ad 안에서 쿠폰 vs 쿠폰 없음: {a.re30.mean():.1%} vs {b.re30.mean():.1%}  차이 {d*100:+.1f}%p [{lo*100:+.1f}, {hi*100:+.1f}]  p={p:.2g}")

print(f"\n[4] 캠페인 판단용: {target} 신규 고객 1인당 (원)")
grp = T.assign(그룹=T.campaign.where(T.campaign != "없음", T.signup_channel.where(T.signup_channel == "social_ad", "기타 채널") + "(쿠폰 없음)"))
grp.loc[grp.campaign != "없음", "그룹"] = "쿠폰(" + grp.campaign + ")"
eco = grp.groupby("그룹").agg(
    고객=("re30", "size"),
    첫주문_매출=("first_amount", "mean"),
    쿠폰_할인액=("first_discount", "mean"),
    재구매율=("re30", "mean"),
    재구매_매출30일=("re30_amount", "mean"),
)
eco["30일_매출합"] = eco.첫주문_매출 + eco.재구매_매출30일
eco["재구매율"] = (eco.재구매율 * 100).round(1)
won = ["첫주문_매출", "쿠폰_할인액", "재구매_매출30일", "30일_매출합"]
eco[won] = eco[won].round(0).astype(int)
print(eco.to_string())
cp = T[T.campaign != "없음"]
if len(cp):
    print(f"    쿠폰 고객 {len(cp):,}명 합계: 첫 주문 순매출 {cp.first_amount.sum():,.0f}원, 할인액 {cp.first_discount.sum():,.0f}원, "
          f"30일 재구매 매출 {cp.re30_amount.sum():,.0f}원")
    later_camp = rep[rep.member_id.isin(cp.index) & rep.campaign_code.notna()]
    print(f"    쿠폰 고객의 재구매 주문 중 쿠폰 사용: {len(later_camp)}건")

print(f"\n[5] 신규 고객 수: {prev} {len(P):,}명 → {target} {len(T):,}명 "
      f"(쿠폰 없음 {int((T.campaign == '없음').sum()):,}, 쿠폰 {int((T.campaign != '없음').sum()):,})")
print("    social_ad 신규 고객:", {m: int(((first.cohort == m) & (first.signup_channel == "social_ad")).sum())
                                 for m in sorted(first.cohort.unique())})

# ---------- 검증 ----------
assert first.re30.sum() == rep.member_id.nunique(), "재구매자 수 불일치"
assert len(T) == rate_tbl(T.groupby(["signup_channel", "campaign"]))["고객"].sum(), "세그먼트 합계 불일치"
assert first.signup_channel.notna().all(), "가입 채널 없는 고객 존재"
print("\n[검증] 재구매자 수, 세그먼트 합계, 가입 채널 연결 모두 통과")
