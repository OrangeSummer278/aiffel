"""가입 채널별 회원 수·구매자 수·평균 구매 (공식 유효 주문 기준).

사용: python analysis/channel_summary.py [데이터폴더] [YYYY-MM]
원본 CSV는 읽기만 한다.
"""
import sys
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "input/data"
MONTH = sys.argv[2] if len(sys.argv) > 2 else None

m = pd.read_csv(f"{D}/members.csv", parse_dates=["signup_ts"])
cu = pd.read_csv(f"{D}/customers.csv")
o = pd.read_csv(f"{D}/orders.csv", parse_dates=["order_ts"])
it = pd.read_csv(f"{D}/order_items.csv")

o["amt"] = o.order_id.map((it.qty * it.unit_price).groupby(it.order_id).sum()).fillna(0)
o = o.merge(cu, on="customer_id", how="left")

cancel_voucher = o.order_id.str.startswith("C")
offset = set(o.loc[cancel_voucher, "ref_order_id"].dropna())
o = o[~((o.status == "canceled") | cancel_voucher | o.order_id.isin(offset))]
if MONTH:
    o = o[o.order_ts.dt.strftime("%Y-%m") == MONTH]
    # 회원 = 해당 월 말까지 가입한 회원 (누적)
    end = pd.Period(MONTH).end_time
    m = m[m.signup_ts <= end]

per = o.groupby("member_id").agg(orders=("order_id", "size"), rev=("amt", "sum"))
m = m.join(per, on="member_id")
m[["orders", "rev"]] = m[["orders", "rev"]].fillna(0)
m["buyer"] = m.orders > 0


def summarize(g):
    n, b = len(g), g.buyer.sum()
    return pd.Series({
        "회원수": n, "구매자수": b,
        "A_가입자당_주문": g.orders.sum() / n, "A_구매자당_주문": g.orders.sum() / b if b else float("nan"),
        "B_가입자당_매출": g.rev.sum() / n, "B_구매자당_매출": g.rev.sum() / b if b else float("nan"),
        "C_주문당_금액": g.rev.sum() / g.orders.sum() if g.orders.sum() else float("nan"),
    })


t = m.groupby("signup_channel").apply(summarize)
t.loc["전체"] = summarize(m)
print("기간:", MONTH or "전체", "| 유효 주문", len(o), "건 | 회원: ", ("~" + MONTH + " 말까지 가입") if MONTH else "전체", len(m), "명")
print(t.round(2).to_string())
print("\n회원 중 member_id 없는 주문(customers 매핑 실패):", o.member_id.isna().sum())
