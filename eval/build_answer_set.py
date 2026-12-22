"""Writes eval/answer_questions.jsonl and checks every expected fact against its circular.

    python eval/build_answer_set.py            # needs data/raw/circulars.jsonl

`expect` = circulars that answer the question. `fact` = a regular expression the
answer must contain, and the expected circular must contain too (checked here).
`expect: []` = nothing in the collection answers it, so the right output is a refusal.
"""
import json
import re
from pathlib import Path

Q = [
    ("When during the day may a commercial bank's recovery agent visit a borrower?", "rbi-13665", r"0?8[:.]00|8 ?am"),
    ("How long must a rural co-operative bank keep recordings of its loan recovery calls?", "rbi-13670", r"six months|6 months"),
    ("How quickly must a small finance bank update its public list of recovery agencies after a change?", "rbi-13666", r"(seven|7) (calendar )?days"),
    ("Can a regional rural bank disable a borrower's mobile phone to recover a loan?", "rbi-13668", r"financ"),
    ("From what date do the new loan recovery conduct rules apply to All India Financial Institutions?", "rbi-13671", r"January 0?1, 2027|1 January 2027"),
    ("How large must the deposits of a credit co-operative society be before it can apply for an urban co-operative bank licence?", "rbi-13772", r"10,?000 crore"),
    ("How many years must a credit society have existed to apply for an urban co-operative bank licence?", "rbi-13772", r"\b10\b|\bten\b"),
    ("What is the most that one member may hold in a society applying to become an urban co-operative bank?", "rbi-13772", r"\b5 ?(per cent|percent|%)|five per"),
    ("What penal interest applied to CRR and SLR shortfalls after the October 2026 Bank Rate change?", "rbi-13728", r"8\.75|10\.75"),
    ("What did the policy repo rate go up to in October 2026?", "rbi-13727", r"5\.50?\b"),
    ("What is the CIMS return code for the non-resident deposits comprehensive single return?", "rbi-13725", r"R012"),
    ("Which bank is the lead bank for the new Old Delhi district?", "rbi-13746", r"Canara"),
    ("Which bank took over as lead bank for Northwest Delhi?", "rbi-13746", r"Union Bank"),
    ("Under the Exim Bank credit line to the Maldives, how much of the contract must be supplied from India?", "rbi-13712", r"\b75\b"),
    ("Is agency commission payable on exports under the Maldives line of credit?", "rbi-13712", r"\bno\b|not"),
    ("Which group was added to the UAPA list of terrorist organisations in September 2026?", "rbi-13713", r"Shahzad Bhatti"),
    ("In the 2026 export and import regulations under FEMA, what was the fifteen month period cut to?", "rbi-13714", r"nine months|9 months"),
    ("Up to what inward remittance is a company exporting services treated as having filed the export declaration form?", "rbi-13750", r"10 lakh"),
    ("How many old FEMA circulars were withdrawn in September 2026 because they no longer applied?", "rbi-13696", r"seven|\b7\b"),
    ("Which novations of OTC derivative contracts do the new novation instructions cover?", "rbi-13706", r"on or after|date of issue"),
    ("How should an All India Financial Institution value unquoted InvIT units?", "rbi-13711", r"\bNAV\b|net asset value"),
    ("May an urban co-operative bank buy shares in the Indian Digital Payment Intelligence Corporation?", "rbi-13691", r"membership|equity"),
    ("When does the interest rate relaxation on fresh FCNR(B) deposits end for rural co-operative banks?", "rbi-13690", r"August 31, 2026|31 August 2026"),
    ("Until when are fresh FCNR(B) deposits at rural co-operative banks exempt from CRR and SLR?", "rbi-13684", r"August 31, 2026|31 August 2026"),
    ("At what time each day must small finance banks publish their bulk deposit rates?", "rbi-13657", r"10[:.](00|10)"),
    ("Where must a payments bank publish the interest rates it pays on deposits?", "rbi-13659", r"website"),
    ("When do small finance banks stop giving the remuneration disclosure in their financial statements?", "rbi-13655", r"April 0?1, 2027|1 April 2027"),
    ("What happened to the remuneration disclosure for payments banks?", "rbi-13651", r"delet"),
    ("What is the minimum ticket size for securitisation notes under the rules for All India Financial Institutions?", "rbi-13756", r"\b1 crore"),
    ("In what form must securitisation notes be held under the small finance bank rules?", "rbi-13754", r"demat"),
    ("Can an EMV chip card be processed from its magnetic stripe from the start?", "rbi-13760", r"\bnot?\b"),
    ("Who bears the customer's loss if a card terminal does not follow the EMV chip and PIN rules?", "rbi-13760", r"acquirer"),
    ("Which model must small finance banks use to value share-linked pay?", "rbi-13654", r"Black.Scholes"),
    ("For which extra customers can rural co-operative banks now accept certified copies of KYC documents?", "rbi-13704", r"foreign portfolio|FPI"),
    ("What minimum leverage ratio must a domestic systemically important bank keep?", "rbi-13743", r"\b4 ?(per cent|percent|%)"),
    ("When do the new operational risk capital requirements for commercial banks take effect?", "rbi-13744", r"April 0?1, 2027|1 April 2027"),
    ("How many hours a day must a business correspondent banking outlet of a commercial bank stay open?", "rbi-13787", r"four|\b4\b"),
    ("What share of votes must approve a fresh issue of depository receipts on InvIT units?", "sebi-105557", r"\b75\b"),
    ("Within how many working days must the stock exchange decide on in-principle approval for InvIT depository receipts?", "sebi-105557", r"\b15\b|fifteen"),
    ("What risk weight does a payments bank apply to its trade exposure as a clearing member of a qualifying central counterparty?", "rbi-13734", r"\b2 ?(per cent|percent|%)|two per"),
]
# Written so the topic is close to banking and markets, then checked to be absent.
NONE = [
    ("How much of my bank deposit is covered by deposit insurance if the bank fails?", r"deposit insurance|DICGC"),
    ("What GST rate applies to credit card annual fees?", r"\bGST\b|goods and services tax"),
    ("What is the interest rate on the employees' provident fund this year?", r"employees.{0,3} provident fund|\bEPFO?\b"),
    ("What is the most a bank can lend against gold jewellery as a share of its value?", r"gold jewel|jewellery"),
    ("What is the daily transaction limit on UPI payments between two people?", r"UPI.{0,80}limit|limit.{0,80}\bUPI\b"),
    ("How long is the free-look period on a new health insurance policy?", r"free.look"),
    ("What tax is deducted when someone sells cryptocurrency in India?", r"crypto|virtual digital asset"),
    ("What is the interest rate on Sovereign Gold Bonds and when can they be redeemed?", r"sovereign gold bond"),
    ("What rent can a bank charge each year for a safe deposit locker?", r"deposit locker|locker rent"),
    ("What lock-in applies to shares given to anchor investors in an IPO?", r"anchor investor"),
]
# For choosing the refusal threshold only. Never scored.
DEV_NONE = [
    ("What is the minimum average balance for a savings account?", r"minimum (average )?balance"),
    ("What stamp duty is charged on a loan agreement?", r"stamp duty"),
    ("How do I open a Public Provident Fund account?", r"public provident fund|\bPPF\b"),
    ("What is the maximum age for joining the National Pension System?", r"national pension system"),
    ("What is the contribution limit for a Sukanya Samriddhi account?", r"sukanya"),
    ("What documents are needed to claim motor insurance after an accident?", r"motor insurance"),
    ("What credit score is needed to get a home loan?", r"credit score"),
    ("What is the fee for a demand draft?", r"demand draft"),
    ("How is capital gains tax worked out on mutual fund units?", r"capital gains"),
    ("What is the minimum lot size for a company listing on an SME exchange?", r"SME (exchange|platform)|lot size"),
]

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    docs = {}
    for line in (root / "data/raw/circulars.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        docs[d["id"]] = re.sub(r"\s+", " ", d["title"] + " " + d["text"])
    earlier = set()
    for line in (root / "eval/questions.jsonl").open(encoding="utf-8"):
        earlier |= set(json.loads(line)["expect"])
    bad = 0
    for q, doc, fact in Q:
        if doc in earlier or not re.search(fact, docs[doc], re.I):
            bad += 1
            print("CHECK", doc, fact, "used before" if doc in earlier else "fact not in circular")
    for q, pat in NONE + DEV_NONE:
        found = [(i, m.group(0), t[max(0, m.start() - 60): m.end() + 60]) for i, t in docs.items() if (m := re.search(pat, t, re.I))]
        if found:
            bad += 1
            print("COVERED?", q, len(found), found[:3])
    rows = [{"id": f"a{i:02}", "question": q, "expect": [d], "fact": f} for i, (q, d, f) in enumerate(Q, 1)]
    rows += [{"id": f"n{i:02}", "question": q, "expect": []} for i, (q, _) in enumerate(NONE, 1)]
    dev = [{"id": f"d{i:02}", "question": q, "expect": []} for i, (q, _) in enumerate(DEV_NONE, 1)]
    for name, data in (("answer_questions.jsonl", rows), ("dev_unanswerable.jsonl", dev)):
        with (root / "eval" / name).open("w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in data)
    print(len(rows), "questions,", len(dev), "dev,", bad, "to check")
