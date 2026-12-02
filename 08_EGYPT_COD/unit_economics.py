"""Egypt cash-on-delivery (Taager-style) unit economics.

Question answered: for every 1,000 EGP spent on Facebook/Instagram ads, how much
comes back, and at what cost per order must a product be killed or scaled?

Funnel: ad spend -> impressions (CPM) -> link clicks (CTR) -> orders (CVR)
        -> confirmed by phone (confirm) -> delivered and paid (deliver).
The marketer earns (selling price - platform price) only on delivered orders.

All inputs below are ASSUMPTIONS to be replaced by real numbers:
- product prices: placeholders until the Taager catalog price is known;
- CPM: public 2026 benchmarks put Egypt Facebook CPM near $1.5-2.5 (~75-125 EGP);
- delivery rate: one vendor estimate puts Egypt COD return-to-origin at 25-35%.
Run:  python3 unit_economics.py   (writes unit_economics_results.md)
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# name: (selling price, platform price) in EGP — placeholders, replace with Taager numbers
PRODUCTS = {
    "projector (~3,299)": (3299, 2500),
    "ramadan decor (~799)": (799, 480),
    "kitchen gadget (~399)": (399, 230),
}

# conversion rate (orders per click) depends strongly on price
CVR = {
    "projector (~3,299)": (0.005, 0.010, 0.020),
    "ramadan decor (~799)": (0.015, 0.030, 0.050),
    "kitchen gadget (~399)": (0.020, 0.040, 0.070),
}

SCEN = {  # pessimistic, base, optimistic
    "cpm": (130.0, 90.0, 60.0),      # EGP per 1,000 impressions
    "ctr": (0.008, 0.013, 0.020),    # link clicks / impressions
    "confirm": (0.70, 0.80, 0.90),   # orders confirmed on the phone
    "deliver": (0.60, 0.70, 0.80),   # confirmed orders delivered and paid
}
REFUSAL_COST = 0.0   # EGP charged to the marketer per refused parcel (Taager states no fees; set if that changes)
BUDGET = 1000.0      # EGP of ad spend


def run(price, cost, cpm, ctr, cvr, confirm, deliver, refusal_cost=REFUSAL_COST, budget=BUDGET):
    margin = price - cost
    clicks = budget / cpm * 1000 * ctr
    orders = clicks * cvr
    confirmed = orders * confirm
    delivered = confirmed * deliver
    profit = delivered * margin - (confirmed - delivered) * refusal_cost - budget
    # break-even cost per RAW order (what Ads Manager reports) and per confirmed order
    be_confirmed = deliver * margin - (1 - deliver) * refusal_cost
    be_raw = confirm * be_confirmed
    return dict(margin=margin, clicks=clicks, orders=orders, delivered=delivered,
                profit=profit, cost_per_order=budget / orders, be_raw=be_raw, be_confirmed=be_confirmed)


def main():
    lines = ["# حاسبة الأرقام: كل 1,000 جنيه إعلانات بترجع كام؟", "",
             "> كل الأرقام هنا **افتراضات** لحد ما نحط سعر المنتج الحقيقي من كتالوج تاجر وأرقام أول إعلان.", ""]
    names = ["متشائم", "متوسط", "متفائل"]
    for prod, (price, cost) in PRODUCTS.items():
        lines += [f"## {prod}: بيع {price} ج، سعر المنصة {cost} ج، ربحك في الأوردر {price - cost} ج", "",
                  "| السيناريو | ضغطات | أوردرات | اتسلّمت | تكلفة الأوردر | صافي الـ 1,000 ج |",
                  "|---|---|---|---|---|---|"]
        for k, nm in enumerate(names):
            r = run(price, cost, SCEN["cpm"][k], SCEN["ctr"][k], CVR[prod][k], SCEN["confirm"][k], SCEN["deliver"][k])
            lines.append(f"| {nm} | {r['clicks']:.0f} | {r['orders']:.1f} | {r['delivered']:.1f} | "
                         f"{r['cost_per_order']:.0f} ج | **{r['profit']:+.0f} ج** |")
        b = run(price, cost, SCEN["cpm"][1], SCEN["ctr"][1], CVR[prod][1], SCEN["confirm"][1], SCEN["deliver"][1])
        lines += ["", f"**خط التعادل:** لو تكلفة الأوردر في Ads Manager **أقل من {b['be_raw']:.0f} ج** "
                      f"(بتأكيد 80% وتسليم 70%) يبقى المنتج بيكسب.",
                  f"- **وسّع** لو التكلفة أقل من {0.6 * b['be_raw']:.0f} ج.",
                  f"- **غيّر الفيديو مرة واحدة** لو بين {0.6 * b['be_raw']:.0f} و{b['be_raw']:.0f} ج.",
                  f"- **اقفل المنتج** لو أعلى من {b['be_raw']:.0f} ج بعد صرف 600 ج.",
                  f"- **اقفل فوراً** لو صرفت {1.5 * b['be_raw']:.0f} ج ولسه مفيش ولا أوردر.", ""]
    lines += ["## الخلاصة", "",
              "- في السيناريو المتوسط تقريباً كل المنتجات **بتخسر شوية**، وفي المتفائل بتكسب كويس.",
              "- يعني الفرق كله في **جودة الفيديو والعرض**: نسبة الضغط (CTR) ونسبة الطلب (CVR).",
              "- عشان كده:",
              "  1. نختبر 3 منتجات بمبالغ صغيرة، ونقفل الخسران بسرعة بالأرقام اللي فوق.",
              "  2. ننشر محتوى عضوي يومياً على تيك توك وريلز. أي أوردر جاي من غير إعلان، ربحه كامل.",
              "- الحاسبة نفسها في `unit_economics.py`. غيّر الأرقام اللي فوق فيها وشغّلها تاني."]
    out = os.path.join(HERE, "unit_economics_results.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
