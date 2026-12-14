import argparse,json,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
NUM=re.compile(r'\d+(?:[.,]\d+|[ \u00a0]\d{3}(?!\d))*')
UNIT=re.compile(r'[ \u00a0]*(?:тысяч(?:а|и|у)?|тысч|тыщ(?:а|и)?|тыс\.?|т\.?[ ]*р\.?|т\.|тр\.?|руб(?:лей|ля|ль)?\.?|р\.?|₽|млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?|[кk]{1,2}|\$|€)(?![а-яa-z])',re.I)
VERT=['Goods','Transport','Realty','Services']
def candidates(df):
 rows=[]; texts=[]; labels=[]
 for i,r in enumerate(df.itertuples(index=False)):
  msgs=json.loads(r.payload)
  for j,m in enumerate(msgs):
   t=m['text']; side=m['side']
   for match in NUM.finditer(t):
    a,b=match.span(); ends={b}; u=UNIT.match(t,b)
    if u:
     ends.add(u.end())
     if t[u.end()-1]=='.': ends.add(u.end()-1)
    for e in sorted(ends):
     s=t[a:e]; left=t[max(0,a-75):a]; right=t[e:e+75]; prev=msgs[j-1]['text'] if j else ''; nxt=msgs[j+1]['text'] if j+1<len(msgs) else ''
     def mask(x): return re.sub(r'\d','0',x.lower())
     text=f'VERT_{r.vertical} SIDE_{side} POS_{min(j,5)} LEN_{len(s)} WHOLE_{t.strip()==s} L '+mask(left)+' AMOUNT '+mask(s)+' END '+mask(right)+' PREV '+mask(prev[-80:])+' NEXT '+mask(nxt[:80])
     rows.append((i,s)); texts.append(text); labels.append(int(s==getattr(r,'target','NONE')))
 return rows,texts,np.array(labels)
def metric(df,p):
 out={}
 for v in VERT:
  mask=df.vertical.to_numpy()==v; y=df.target.to_numpy()[mask]; z=np.asarray(p)[mask]; den=sum(y!='NONE')+sum(z!='NONE'); out[v]=2*sum((y==z)&(y!='NONE'))/max(1,den)
 return out
def choose(rows,scores,n,thresholds,vertical):
 best=np.full(n,-1.); pred=np.full(n,'NONE',dtype=object)
 for (i,s),p in zip(rows,scores):
  if p>best[i]: best[i]=p; pred[i]=s
 return np.where(best>=np.array([thresholds[v] for v in vertical]),pred,'NONE')
def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--output',default='answer.csv'); args=p.parse_args(); path=Path(args.data)
 def read(n):
  if path.is_dir(): return pd.read_csv(path/n,dtype=str,keep_default_na=False)
  with zipfile.ZipFile(path) as z: return pd.read_csv(z.open(n),dtype=str,keep_default_na=False)
 train,val,test=[read(n+'.csv') for n in ('train','val','test')]
 tr,tt,y=candidates(train); vr,vt,_=candidates(val); print('Candidates',len(tr),len(vr),flush=True)
 vec=TfidfVectorizer(analyzer='word',ngram_range=(1,3),min_df=3,max_features=60000,sublinear_tf=True,dtype=np.float32)
 X=vec.fit_transform(tt); V=vec.transform(vt); model=LogisticRegression(C=8,max_iter=80,solver='liblinear',random_state=42); model.fit(X,y); scores=model.predict_proba(V)[:,1]; thresholds={v:.5 for v in VERT}
 for v in VERT:
  thresholds[v]=max(np.arange(.05,.91,.025),key=lambda q:metric(val,choose(vr,scores,len(val),{**thresholds,v:q},val.vertical))[v])
 pred=choose(vr,scores,len(val),thresholds,val.vertical); result=metric(val,pred); print('Thresholds',thresholds,'F1',result,'Macro',np.mean(list(result.values())),flush=True)
 covered={i for i,s in vr if s==val.target.iloc[i]}; print('Candidate recall',len(covered)/sum(val.target!='NONE'),flush=True)
 errors=val.loc[(pred!=val.target.to_numpy()) & (val.target!='NONE'),['vertical','target']].copy(); errors['prediction']=pred[errors.index]; print(errors.head(15).to_string(index=False),flush=True)
 rr,tx,_=candidates(test); out=choose(rr,model.predict_proba(vec.transform(tx))[:,1],len(test),thresholds,test.vertical); answer=pd.DataFrame({'chat_id':test.chat_id,'target_price':out}); answer.to_csv(args.output,index=False,encoding='utf-8'); check=pd.read_csv(args.output,dtype=str,keep_default_na=False); assert list(check.columns)==['chat_id','target_price'] and check.chat_id.is_unique and check.chat_id.tolist()==test.chat_id.tolist() and check.target_price.ne('').all(); print('Verified',len(check),flush=True)
if __name__=='__main__': main()
