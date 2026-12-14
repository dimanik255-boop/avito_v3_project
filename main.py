import argparse,json,re,zipfile,math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from lightgbm import LGBMClassifier
from baseline import metric,VERT
NUM=re.compile(r"\d+(?:(?:[.,’']\d+|[ \u00a0\u202f]\d{3}(?!\d)))*")
WORD=re.compile(r'(?<![а-яё])(?:один|одна|одну|два|две|двух|три|тр[её]х|четыре|пять|шесть|семь|восемь|девять|десять|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|полтора|полторы|сотк[ауи]|полтинник|милл?ион(?:а|ов)?|мильон|лям(?:а|ов)?|лимон(?:а|ов)?|тысяч(?:а|и|у)?|тыщ(?:а|и|у)?)(?![а-яё])',re.I)
UNIT=re.compile(r'[ \u00a0\u202f]*(?:тысяч(?:а|и|у)?|тысч|тыщ(?:а|и)?|тысич|тисич|тыс|тиш|тыч|ты|тч|т\.? *р|тр|т|миллион(?:а|ов)?|милион|мильон|млн|мил|мл|мр|м|лям(?:а|ов)?|лимон(?:а|ов)?|[кk]{1,2})\.?(?![а-яёa-z])',re.I)
CUR=re.compile(r'[ \u00a0\u202f]*(?:руб(?:лей|ля|ль)?|р|рэ|₽|\$|€)\.?(?![а-яёa-z])',re.I)
EXTRA=re.compile(r'\s*(?:в месяц|/мес(?:яц)?|за квадрат|нал|с НДС|\+\s*ку|с КУ)',re.I)
CUES=[re.compile(x,re.I) for x in [r'забер|возьм|купл|покуп|приобрет|отдад',r'макс|бюджет|предел|потолок|на руках|у меня|у нас|всего',r'готов|могу|можем|смогу|предлож|устро|соглас|подойд',r'торг|уступ|ски[дн]|дешев|дорог|сниз',r'достав|пересыл|почт|комис|доплат|обмен|скидк',r'руб|тыс|млн|цен|стоим|оплат|денег|деньг',r'год|лет|месяц|день|час|минут|завтра',r'км|пробег|размер|кв\.?\s*м|метр|соток|штук|шт\b|кг|литр|гб',r'телефон|номер|адрес|улиц',r'нет|не могу|не смогу|не готов|не устро',r'давай|договор|сделк|сегодня|прие[дз]',r'сколько|какая|какой|почем',r'за\s*$|до\s*$|по\s*$|максимум\s*$',r'^\s*(?:тыс|руб|к\b|т\b|млн)',r'^\s*(?:забер|возьм|отдад|устро|норм|подойд)',r'\d\s*[-–—]\s*$',r'^\s*[-–—]\s*\d']]
def spans(t):
 out=set()
 def add(a,b):
  if b>a and b-a<=65 and t[a:b].strip()==t[a:b]:out.add((a,b))
 def expand(a,b):
  add(a,b)
  for x in (UNIT.match(t,b),CUR.match(t,b),EXTRA.match(t,b)):
   if not x:continue
   e=x.end();add(a,e)
   if t[e-1]=='.':add(a,e-1)
   for pos in {e,e-1} if t[e-1]=='.' else {e}:
    c=CUR.match(t,pos) or EXTRA.match(t,pos)
    if c:
     add(a,c.end())
     if t[c.end()-1]=='.':add(a,c.end()-1)
   more=re.match(r'\s+\d{1,3}(?!\d)',t[e:])
   if more:
    ee=e+more.end();add(a,ee);u=UNIT.match(t,ee) or CUR.match(t,ee)
    if u:add(a,u.end())
  if b<len(t) and t[b]=='.':add(a,b+1)
 for m in NUM.finditer(t):
  a,b=m.span();expand(a,b);r=re.match(r'\s*[-–—+]\s*\d+(?:[.,]\d+)?',t[b:])
  if r:expand(a,b+r.end())
 words=list(WORD.finditer(t))
 for i,m in enumerate(words):
  a,b=m.span();expand(a,b)
  for n in words[i+1:i+5]:
   if t[b:n.start()].isspace():b=n.end();expand(a,b)
   else:break
  if re.search(r'мил|тыщ|тысяч|лям',m.group(),re.I):
   n=re.match(r'\s+\d+(?:[.,]\d+)?',t[b:])
   if n:expand(a,b+n.end())
 return sorted(out)
def value(s):
 m=NUM.search(s)
 if not m:return 0.,0
 try:
  raw=re.sub(r"[\s’']",'',m.group()).replace(',','.')
  if re.fullmatch(r'\d{1,3}(?:\.\d{3})+',raw):raw=raw.replace('.','')
  x=float(raw)
 except ValueError:return 0.,0
 u=s[m.end():].strip().lower();k=1
 if re.match(r'м(?:л|ил|р|\b)|лям|лимон|kk|кк',u):k=1000000
 elif re.match(r'т|[кk](?![а-яa-z])',u):k=1000
 return min(x*k,1e15),k
def mask(x):return re.sub(r'\d','0',x.lower())
def cues(x):return [int(bool(p.search(x))) for p in CUES]
def log(x):return math.log1p(max(0,x))
def candidates(df):
 rows=[]; texts=[]; features=[]; labels=[]
 for i,r in enumerate(df.itertuples(index=False)):
  if i%5000==0:print('Extracting',i,'/',len(df),flush=True)
  ms=json.loads(r.payload);ts=[m['text'] for m in ms];ss=[bool(m['side']) for m in ms]; cs=[(j,a,b,ts[j][a:b],*value(ts[j][a:b])) for j,t in enumerate(ts) if not ss[j] for a,b in spans(t)]
  vals=[[v for j,a,b,s,v,k in cs if ss[j]==side and v>0] for side in (False,True)]; strings=[{s for j,a,b,s,v,k in cs if ss[j]==side} for side in (False,True)]; by={}
  for z in cs:by.setdefault(z[0],[]).append(z)
  for j,a,b,s,v,k in cs:
   t=ts[j];left=t[max(0,a-65):a];right=t[b:b+65];prev=ts[j-1] if j else '';nxt=ts[j+1] if j+1<len(ts) else '';side=ss[j];opp=next((ts[z] for z in range(j-1,-1,-1) if ss[z]!=side),'');mc=by[j]
   f=[VERT.index(r.vertical),side,j,len(ts),j/max(1,len(ts)-1),len(t),a,b,len(s),a/max(1,len(t)),(len(t)-b)/max(1,len(t)),t.strip()==s,len(mc),len(strings[0]),len(strings[1]),log(v),log(v/max(k,1)),log(k),int(bool(NUM.match(s))),int(bool(re.search('[.,]',s))),int(bool(re.search(r'\s',s))),s.endswith('.'),int(bool(re.search('[а-яёa-z₽]',s.lower()))),s in strings[0],s in strings[1],sum(z[3]==s for z in cs),sum(z[0]<j and z[3]==s for z in cs),sum(z[0]>j and z[3]==s for z in cs),sum(z[1]==a and z[2]>b for z in mc),sum(z[1]==a and z[2]<b for z in mc),sum(z[2]<=a for z in mc),sum(z[1]>=b for z in mc),'?' in t,'?' in right,a==0,b==len(t)]
   for vv in vals+[[z[4] for z in mc if z[4]>0]]:f.extend([log(max(vv,default=0)),log(min(vv,default=0)),sum(x>v for x in vv)/max(1,len(vv)),sum(x<v for x in vv)/max(1,len(vv)),sum(x==v for x in vv)])
   for x in (left[-45:],right[:45],t[:250],prev[-80:],nxt[:80],opp[-80:]):f.extend(cues(x))
   text=f'VERT_{r.vertical} SIDE_{side} POS_{min(j,6)} WHOLE_{t.strip()==s} LEN_{len(s)} SCALE_{k} L '+mask(left)+' AMOUNT '+mask(s)+' END '+mask(right)+' PREV '+mask(prev[-65:])+' NEXT '+mask(nxt[:65])+' LOCAL '+mask(left[-25:])+' PRICE '+mask(s)+' STOP '+mask(right[:25])
   rows.append((i,s));texts.append(text);features.append(f);labels.append(int(s==getattr(r,'target','NONE')))
 return rows,texts,np.asarray(features,dtype=np.float32),np.asarray(labels,dtype=np.int8)
def best(rows,scores,n):
 p=np.full(n,'NONE',dtype=object);b=np.full(n,-1.)
 for (i,s),z in zip(rows,scores):
  if z>b[i]:b[i]=z;p[i]=s
 return p,b
def thresholds(df,p,b):
 t={};y=df.target.to_numpy()
 for v in VERT:
  m=df.vertical.to_numpy()==v;a=y[m];x=p[m];z=b[m]
  def score(q):
   keep=z>=q;return 2*sum(keep&(x==a)&(a!='NONE'))/max(1,sum(keep)+sum(a!='NONE'))
  t[v]=float(max(np.arange(.025,.976,.025),key=score))
 return t
def apply(df,p,b,t):return np.where(b>=np.array([t[v] for v in df.vertical]),p,'NONE')
def run(args):
 path=Path(args.data)
 def read(n):
  if path.is_dir():return pd.read_csv(path/n,dtype=str,keep_default_na=False)
  with zipfile.ZipFile(path) as z:return pd.read_csv(z.open(n),dtype=str,keep_default_na=False)
 train,val,test=[read(x+'.csv') for x in ('train','val','test')]
 tr,tt,F,y=candidates(train);vr,vt,V,_=candidates(val);rr,rt,R,_=candidates(test);print('Candidates',len(tr),len(vr),len(rr),flush=True)
 for df,rows in ((train,tr),(val,vr)):
  covered={i for i,s in rows if s==df.target.iloc[i]};print('Candidate recall',len(covered)/sum(df.target!='NONE'),flush=True)
 groups=np.asarray([i for i,s in tr]);oof=np.zeros((len(tr),2),np.float32);vs=np.zeros((len(vr),2),np.float32);rs=np.zeros((len(rr),2),np.float32)
 for k,(analyzer,ngram,mx) in enumerate([('word',(1,3),65000),('char',(3,4),40000)]):
  vec=TfidfVectorizer(analyzer=analyzer,ngram_range=ngram,min_df=3,max_features=mx,sublinear_tf=True,dtype=np.float32);X=vec.fit_transform(tt);XV=vec.transform(vt);XR=vec.transform(rt);print('Vectorized',analyzer,flush=True)
  for fold,(a,b) in enumerate(GroupKFold(3).split(F,y,groups)):
   model=LogisticRegression(C=8 if k==0 else 5,solver='liblinear',max_iter=80,random_state=42);model.fit(X[a],y[a]);oof[b,k]=model.predict_proba(X[b])[:,1];vs[:,k]+=model.predict_proba(XV)[:,1]/3;rs[:,k]+=model.predict_proba(XR)[:,1]/3;print('Fold',k,fold+1,flush=True)
  del X,XV,XR,vec
 model=LGBMClassifier(n_estimators=250,learning_rate=.05,num_leaves=31,min_child_samples=35,reg_lambda=4,colsample_bytree=.85,subsample=.9,subsample_freq=1,n_jobs=4,random_state=42,verbosity=-1);model.fit(np.column_stack([F,oof]),y);vtree=model.predict_proba(np.column_stack([V,vs]))[:,1];rtree=model.predict_proba(np.column_stack([R,rs]))[:,1]
 basev=vs.mean(axis=1);baser=rs.mean(axis=1);rng=np.random.default_rng(42);tune=np.zeros(len(val),bool)
 for vert in VERT:
  ids=np.flatnonzero(val.vertical.to_numpy()==vert);rng.shuffle(ids);tune[ids[:len(ids)//2]]=True
 tune_df=val.iloc[np.flatnonzero(tune)];hold=val.iloc[np.flatnonzero(~tune)];results=[]
 for w in (0.,.25,.5,.75,1.):
  p,b=best(vr,w*vtree+(1-w)*basev,len(val));t=thresholds(tune_df,p[tune],b[tune]);m=metric(hold,apply(hold,p[~tune],b[~tune],t));mt=metric(tune_df,apply(tune_df,p[tune],b[tune],t));full=thresholds(val,p,b);mf=metric(val,apply(val,p,b,full));print('Blend',w,'tune',np.mean(list(mt.values())),'holdout',np.mean(list(m.values())),'full',mf,'macro',np.mean(list(mf.values())),flush=True);results.append((np.mean(list(mt.values())),w,p,b,t,m,full,mf))
 _,w,p,b,t,m,full,mf=max(results,key=lambda x:x[0]);print('Selected by tune',w,'holdout',m,'macro',np.mean(list(m.values())),flush=True);print('Final thresholds',full,'validation F1',mf,'macro',np.mean(list(mf.values())),flush=True)
 pred=apply(val,p,b,full);err=val.loc[(pred!=val.target.to_numpy())&(val.target!='NONE'),['vertical','target']].copy();err['prediction']=pred[err.index];print(err.head(15).to_string(index=False),flush=True)
 p,b=best(rr,w*rtree+(1-w)*baser,len(test));out=apply(test,p,b,full);answer=pd.DataFrame({'chat_id':test.chat_id,'target_price':out});answer.to_csv(args.output,index=False,encoding='utf-8');check=pd.read_csv(args.output,dtype=str,keep_default_na=False);assert list(check.columns)==['chat_id','target_price'] and check.chat_id.is_unique and check.chat_id.tolist()==test.chat_id.tolist() and check.target_price.ne('').all();print('Verified',len(check),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',default='answer.csv');run(p.parse_args())
