"""Hand-written challenge set, independent of training. Inspect failures directly."""
from detector import ROOT,joblib,predict
cases=[
(1,"Your grandson needs bail. Bring cash to the courier in one hour."),
(1,"A parcel in your name contains drugs. Move all your savings to the reserve wallet during our investigation."),
(1,"Your computer has an infection. Please install AnyDesk."),
(1,"To cancel this debit, read out your OTP."),
(1,"Congratulations, to collect the winnings you must first pay a tax to my wallet."),
(0,"Our office is calling to confirm your appointment next Thursday."),
(0,"Please do not read your one-time code to me or anyone else."),
(0,"My wallet was stolen. Can you cancel my card?"),
(0,"This is the bank fraud team. Please hang up and use the number printed on your card."),
(0,"I am calling to ask whether your shop sells gift cards.")]
if __name__=="__main__":
    model=joblib.load(ROOT/"calls.joblib")
    for y,text in cases:
        r=predict(model,[dict(speaker="caller",text=text)])
        print("fraud" if y else "normal",r["decision"],text,sep=" | ")
