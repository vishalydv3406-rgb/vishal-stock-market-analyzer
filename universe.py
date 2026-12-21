US={'A':'Agilent Technologies','AA':'Alcoa','AAL':'American Airlines','AAPL':'Apple','AAP':'Advance Auto Parts'}
IN={'RELIANCE':'Reliance Industries','TCS':'Tata Consultancy Services','INFY':'Infosys','HDFCBANK':'HDFC Bank','ICICIBANK':'ICICI Bank','ITC':'ITC'}
NAMES={**US,**IN}
SECTOR=dict(zip(NAMES,['Health care','Materials','Industrials','Technology','Consumer discretionary','Energy','Technology','Technology','Financials','Financials','Consumer staples']))
def market(s): return 'NSE' if s in IN else ('Nasdaq' if s in ['AAPL','AAL'] else 'NYSE')
