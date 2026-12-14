"""Titanic ML Lab – complete, self-installing desktop application.

Run: python Titanic_ML_Lab_Complete_with_Confusion_Matrix.py
Install/check dependencies only: python Titanic_ML_Lab_Complete_with_Confusion_Matrix.py --install-only
Requires Python 3.10+ with Tkinter. Internet is needed only to install packages.
The Titanic dataset is embedded in this script.
"""
import sys
import subprocess
import re
from importlib import metadata

# Minimum compatible versions. pip selects versions supported by your Python.
REQUIREMENTS = {
    'numpy': '1.26.4',
    'pandas': '2.2.2',
    'scikit-learn': '1.4.2',
    'matplotlib': '3.8.4',
}


def version_tuple(version):
    """Extract the numeric release portion of a package version."""
    match = re.match(r'^(\d+(?:\.\d+)*)', version)
    parts = tuple(map(int, match.group(1).split('.'))) if match else ()
    return parts + (0,) * max(0, 3 - len(parts))


def ensure_dependencies():
    """Install missing/outdated dependencies using the running interpreter."""
    if sys.version_info < (3, 10):
        raise RuntimeError('Python 3.10 or newer is required. Python 3.11 or 3.12 is recommended.')

    try:
        import tkinter
    except ImportError as exc:
        raise RuntimeError(
            'Tkinter is missing. On Windows, modify/reinstall Python from python.org '
            'and enable Tcl/Tk and IDLE. On Ubuntu/Debian, install python3-tk. '
            'Tkinter is not installed through pip.'
        ) from exc

    needed = []
    print('Checking Titanic ML Lab dependencies...', flush=True)
    for package, minimum in REQUIREMENTS.items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        if installed is None or version_tuple(installed) < version_tuple(minimum):
            needed.append(package)
            print(f'  {package}: installation/update required', flush=True)
        else:
            print(f'  {package}: {installed} (OK)', flush=True)

    if needed:
        print('\nInstalling required packages. Internet access is needed for this step.', flush=True)
        pip_check = subprocess.run([sys.executable, '-m', 'pip', '--version'],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if pip_check.returncode != 0:
            subprocess.check_call([sys.executable, '-m', 'ensurepip', '--upgrade'])
        # Resolve all direct requirements together to avoid incompatible dependencies.
        specs = [f'{name}>={minimum}' for name, minimum in REQUIREMENTS.items()]
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', *specs])

    # Check actual imports, not just package metadata, before opening the app.
    subprocess.check_call([sys.executable, '-c',
        'import numpy, pandas, sklearn, matplotlib; '
        'from sklearn.preprocessing import OneHotEncoder; '
        'from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg; '
        'OneHotEncoder(sparse_output=False)'])
    print('All required packages are ready.', flush=True)


if __name__ == '__main__':
    try:
        ensure_dependencies()
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f'\nSetup failed: {exc}', file=sys.stderr)
        print('Run the script in Command Prompt to see the full error. '
              'Check your internet connection and Python installation. '
              'If pip reports a permissions or externally-managed-environment error, '
              'create and use a Python virtual environment.', file=sys.stderr)
        raise SystemExit(1)
    if '--install-only' in sys.argv:
        raise SystemExit(0)
    print('Starting Titanic ML Lab...', flush=True)

# Titanic ML Lab v4 with a dedicated confusion matrix tab.

import base64, gzip, io, math, sys, itertools, threading, queue
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.inspection import permutation_importance
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

FEATURES = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']
CATEGORICAL = ['Pclass','Sex','Embarked']
LABELS = {'Pclass':'Kelas tiket (Pclass)','Sex':'Jenis kelamin (Sex)','Age':'Usia (Age)','SibSp':'Saudara/pasangan (SibSp)','Parch':'Orang tua/anak (Parch)','Fare':'Harga tiket (Fare)','Embarked':'Pelabuhan (Embarked)'}
MODELS = ['Logistic Regression','Decision Tree','Random Forest','K-Nearest Neighbors','Support Vector Machine','Gaussian Naive Bayes','Gradient Boosting']
DEFAULT = {'Pclass':'3','Sex':'female','Age':'28','SibSp':'0','Parch':'0','Fare':'20','Embarked':'S'}
DESCRIPTIONS = {'Logistic Regression':'Model linier untuk peluang kelas.', 'Decision Tree':'Aturan keputusan bercabang.', 'Random Forest':'Gabungan banyak pohon keputusan.', 'K-Nearest Neighbors':'Prediksi berdasarkan tetangga terdekat.', 'Support Vector Machine':'Pemisah kelas nonlinier (RBF), dengan estimasi probabilitas.', 'Gaussian Naive Bayes':'Model probabilistik dengan asumsi independensi bersyarat.', 'Gradient Boosting':'Pohon kecil berurutan untuk memperbaiki kesalahan.'}
SEED = 42
BG='#F8F2FA'; WHITE='#FFFFFF'; PLUM='#49265F'; PURPLE='#8244A1'; PINK='#B32D79'; INK='#34243D'; MUTED='#725D7C'; LINE='#E9DDED'; TEAL='#15796E'; GOLD='#A86819'
# Embedded CSV: public historical Titanic sample bundled with Gradio (891 labelled rows).
DATA_B64 = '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'

def load_builtin():
    return pd.read_csv(io.BytesIO(gzip.decompress(base64.b64decode(DATA_B64))))

def validate_data(raw):
    required=['Survived']+FEATURES
    missing=[c for c in required if c not in raw.columns]
    if missing: raise ValueError('Kolom wajib tidak tersedia: '+', '.join(missing))
    d=raw[required].copy()
    y=pd.to_numeric(d.Survived,errors='coerce')
    if y.isna().any() or not y.isin([0,1]).all(): raise ValueError('Survived wajib bernilai 0 atau 1, tanpa data kosong.')
    d['Survived']=y.astype(int)
    for f in ['Pclass','Age','SibSp','Parch','Fare']:
        old=d[f]; val=pd.to_numeric(old,errors='coerce')
        if (old.notna() & val.isna()).any() or np.isinf(val.dropna()).any(): raise ValueError(f'{f} mengandung angka tidak valid.')
        if f=='Pclass': valid=val.isin([1,2,3])|val.isna()
        elif f in ['SibSp','Parch']: valid=((val>=0)&(val%1==0))|val.isna()
        elif f=='Age': valid=val.between(0,120)|val.isna()
        else: valid=(val>=0)|val.isna()
        if not valid.all(): raise ValueError(f'{f} mengandung nilai di luar aturan.')
        d[f]=val.astype(float)
    for f, allowed in [('Sex',['male','female']),('Embarked',['S','C','Q'])]:
        v=d[f].map(lambda x: (str(x).strip().lower() if f=='Sex' else str(x).strip().upper()) if pd.notna(x) else np.nan)
        if not (v.isin(allowed)|v.isna()).all(): raise ValueError(f'Kategori {f} tidak valid: gunakan {", ".join(allowed)}.')
        d[f]=v
    if len(d)<40 or d.Survived.value_counts().min()<10 or d.Survived.nunique()!=2: raise ValueError('Minimal 40 baris dan 10 contoh per kelas diperlukan.')
    return d

def make_model(name):
    return {'Logistic Regression':lambda:LogisticRegression(max_iter=2000,random_state=SEED), 'Decision Tree':lambda:DecisionTreeClassifier(max_depth=5,random_state=SEED), 'Random Forest':lambda:RandomForestClassifier(n_estimators=120,max_depth=7,random_state=SEED,n_jobs=1), 'K-Nearest Neighbors':lambda:KNeighborsClassifier(n_neighbors=7), 'Support Vector Machine':lambda:SVC(probability=True,random_state=SEED), 'Gaussian Naive Bayes':lambda:GaussianNB(), 'Gradient Boosting':lambda:GradientBoostingClassifier(random_state=SEED)}[name]()

def train_model(data, features, name, test_size=.25):
    if not features: raise ValueError('Pilih minimal satu fitur.')
    X=data[features]; y=data.Survived
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=test_size,random_state=SEED,stratify=y)
    if Xtr.isna().all().any(): raise ValueError('Ada fitur terpilih yang seluruh nilai training-nya kosong.')
    cats=[f for f in features if f in CATEGORICAL]; nums=[f for f in features if f not in CATEGORICAL]
    trans=[]
    if nums: trans.append(('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums))
    if cats: trans.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cats))
    model=Pipeline([('prep',ColumnTransformer(trans)),('model',make_model(name))]); model.fit(Xtr,ytr)
    prob=model.predict_proba(Xte)[:,1]; pred=(prob>=.5).astype(int)
    metrics={'Accuracy':accuracy_score(yte,pred),'Balanced accuracy':balanced_accuracy_score(yte,pred),'Precision':precision_score(yte,pred,zero_division=0),'Recall':recall_score(yte,pred,zero_division=0),'F1-score':f1_score(yte,pred,zero_division=0),'ROC-AUC':roc_auc_score(yte,prob)}
    imp=permutation_importance(model,Xte,yte,scoring='roc_auc',n_repeats=10,random_state=SEED,n_jobs=1)
    return dict(model=model,features=list(features),name=name,Xtr=Xtr,Xte=Xte,yte=yte,ytr=ytr,prob=prob,pred=pred,metrics=metrics,cm=confusion_matrix(yte,pred,labels=[0,1]),importance=imp.importances_mean,spread=imp.importances_std,background=Xtr.sample(min(32,len(Xtr)),random_state=SEED),baseline_accuracy=max(ytr.mean(),1-ytr.mean())) | {'baseline_test':float(np.mean(yte==int(ytr.mean()>=.5)))}

def passenger_frame(values,features):
    row={}
    for f in features:
        v=str(values[f]).strip()
        if not v: row[f]=np.nan; continue
        if f in ['Sex','Embarked']:
            v=v.lower() if f=='Sex' else v.upper()
            if v not in (['male','female'] if f=='Sex' else ['S','C','Q']): raise ValueError(f'Nilai {f} tidak valid.')
            row[f]=v; continue
        try: val=float(v.replace(',','.'))
        except ValueError: raise ValueError(f'{f} harus berupa angka.')
        if not math.isfinite(val) or val<0: raise ValueError(f'{f} harus berupa angka nonnegatif.')
        if f=='Pclass' and val not in [1,2,3]: raise ValueError('Pclass harus 1, 2, atau 3.')
        if f=='Age' and val>120: raise ValueError('Usia maksimal 120.')
        if f in ['SibSp','Parch'] and not val.is_integer(): raise ValueError(f'{f} harus bilangan bulat.')
        row[f]=val
    return pd.DataFrame([row],columns=features)

def local_shapley(result, row):
    """Exact subset Shapley for empirical interventional probability game.
    Background approximates the training distribution with 32 fixed rows.
    """
    features=result['features']; bg=result['background']; n=len(features); k=len(bg)
    batches=[]
    for mask in range(1<<n):
        sample=bg.copy()
        for i,f in enumerate(features):
            if mask&(1<<i): sample[f]=row.iloc[0][f]
        batches.append(sample)
    v=result['model'].predict_proba(pd.concat(batches,ignore_index=True))[:,1].reshape(-1,k).mean(axis=1)
    phi=np.zeros(n)
    for i in range(n):
        for mask in range(1<<n):
            if mask&(1<<i): continue
            s=mask.bit_count(); w=1/(n*math.comb(n-1,s))
            phi[i]+=w*(v[mask|(1<<i)]-v[mask])
    return float(v[0]),float(v[-1]),phi

class App(tk.Tk):
    def __init__(self):
        super().__init__(); self.title('Titanic ML Lab | Machine Learning & Explainability'); self.geometry(f'{min(1360, self.winfo_screenwidth()-60)}x{min(850, self.winfo_screenheight()-100)}'); self.minsize(850,520); self.configure(bg=BG)
        self.data=validate_data(load_builtin()); self.source='Dataset Titanic bawaan'; self.result=None; self.busy=False; self.events=queue.Queue(); self.history=[]; self.figures=[]
        self.vars={f:tk.BooleanVar(value=True) for f in FEATURES}; self.modelvar=tk.StringVar(value='Random Forest'); self.testvar=tk.StringVar(value='25%'); self.status=tk.StringVar(value='Siap. Pilih algoritma dan fitur, lalu latih model.'); self.passvars={f:tk.StringVar(value=DEFAULT[f]) for f in FEATURES}; self.sourcevar=tk.StringVar(); self.configvar=tk.StringVar(value='Belum ada model yang dilatih'); self.predvar=tk.StringVar(value='—'); self.probvar=tk.StringVar(value='Latih model terlebih dahulu.'); self.localvar=tk.StringVar(value='Jalankan simulasi untuk melihat kontribusi fitur.'); self.metricvars={m:tk.StringVar(value='—') for m in ['Accuracy','Balanced accuracy','Precision','Recall','F1-score','ROC-AUC']}
        self.setup_style(); self.build(); self.dataset_info(); self.after(100,self.poll)
        for v in self.passvars.values(): v.trace_add('write',self.profile_changed)
    def setup_style(self):
        s=ttk.Style(self); s.theme_use('clam'); s.configure('.',font=('Segoe UI',10),background=BG,foreground=INK); s.configure('TFrame',background=BG); s.configure('Card.TFrame',background=WHITE); s.configure('TLabel',background=BG,foreground=INK); s.configure('Card.TLabel',background=WHITE,foreground=INK); s.configure('Muted.TLabel',background=BG,foreground=MUTED); s.configure('TCheckbutton',background=BG,foreground=INK); s.map('TCheckbutton',background=[('active',BG)]); s.configure('TButton',padding=(12,8),background=WHITE,foreground=PLUM,bordercolor=LINE); s.map('TButton',background=[('active','#F0E1F4'),('disabled','#EAE5EB')]); s.configure('Primary.TButton',background=PINK,foreground=WHITE,bordercolor=PINK,font=('Segoe UI',10,'bold')); s.map('Primary.TButton',background=[('disabled','#C6ABC1'),('active','#94205F')],foreground=[('disabled',WHITE)]); s.configure('TNotebook',background=BG,borderwidth=0); s.configure('TNotebook.Tab',padding=(7,8),background='#EEDFF2',foreground=PLUM); s.map('TNotebook.Tab',background=[('selected',WHITE)],foreground=[('selected',PINK)]); s.configure('Treeview',background=WHITE,fieldbackground=WHITE,rowheight=26,foreground=INK,bordercolor=LINE); s.configure('Treeview.Heading',background='#EEDFF2',foreground=PLUM,font=('Segoe UI',9,'bold')); s.configure('TCombobox',fieldbackground=WHITE); s.configure('TEntry',fieldbackground=WHITE)
    def label(self,parent,text='',size=10,bold=False,fg=INK,bg=BG,**kw): return tk.Label(parent,text=text,font=('Segoe UI',size,'bold' if bold else 'normal'),fg=fg,bg=bg,anchor='w',**kw)
    def build(self):
        head=tk.Frame(self,bg=PLUM,padx=16,pady=10); head.pack(fill='x'); self.trainbutton=ttk.Button(head,text='▶  Latih & evaluasi model',style='Primary.TButton',command=self.start_train); self.trainbutton.pack(side='right',padx=(12,0)); self.label(head,'TITANIC / ML LAB',20,True,WHITE,PLUM).pack(side='left'); self.label(head,'Machine Learning • Explainable AI',10,False,'#EBD5F2',PLUM).pack(side='left',padx=12)
        body=ttk.Frame(self,padding=(12,8)); body.pack(fill='both',expand=True)
        side_shell=ttk.Frame(body,width=284); side_shell.pack(side='left',fill='y',padx=(0,10)); side_shell.pack_propagate(False)
        self.side_canvas=tk.Canvas(side_shell,bg=BG,highlightthickness=0,width=260); scroll=ttk.Scrollbar(side_shell,orient='vertical',command=self.side_canvas.yview); scroll.pack(side='right',fill='y'); self.side_canvas.pack(side='left',fill='both',expand=True); self.side_canvas.configure(yscrollcommand=scroll.set)
        side=ttk.Frame(self.side_canvas,padding=(0,0,5,0)); window=self.side_canvas.create_window((0,0),window=side,anchor='nw'); side.bind('<Configure>',lambda e:self.side_canvas.configure(scrollregion=self.side_canvas.bbox('all'))); self.side_canvas.bind('<Configure>',lambda e:self.side_canvas.itemconfigure(window,width=e.width))
        def wheel(e):
            if getattr(e,'num',None)==4: steps=-1
            elif getattr(e,'num',None)==5: steps=1
            else: steps=-int(e.delta/120) or (-1 if e.delta>0 else 1)
            self.side_canvas.yview_scroll(steps,'units'); return 'break'
        def bind_wheel(widget):
            for child in widget.winfo_children(): bind_wheel(child)
            for event in ('<MouseWheel>','<Button-4>','<Button-5>'): widget.bind(event,wheel,add='+')
        main=ttk.Frame(body); main.pack(side='left',fill='both',expand=True)
        self.label(side,'01  Konfigurasi model',15,True,PLUM).pack(fill='x',pady=(0,6)); self.label(side,'Dataset',10,True).pack(fill='x'); self.label(side,size=9,fg=MUTED,textvariable=self.sourcevar,wraplength=270,justify='left').pack(fill='x',pady=4); row=ttk.Frame(side); row.pack(fill='x',pady=(0,8)); self.loadbutton=ttk.Button(row,text='Buka CSV',command=self.open_data); self.loadbutton.pack(side='left',expand=True,fill='x'); self.resetbutton=ttk.Button(row,text='Bawaan',command=self.reset_data); self.resetbutton.pack(side='left',expand=True,fill='x',padx=(5,0)); self.label(side,'Algoritma',10,True).pack(fill='x'); self.modelbox=ttk.Combobox(side,textvariable=self.modelvar,values=MODELS,state='readonly'); self.modelbox.pack(fill='x',pady=(3,4)); self.modeldesc=self.label(side,DESCRIPTIONS[self.modelvar.get()],9,fg=MUTED,wraplength=270,justify='left'); self.modeldesc.pack(fill='x'); self.modelbox.bind('<<ComboboxSelected>>',lambda e:self.modeldesc.configure(text=DESCRIPTIONS[self.modelvar.get()])); self.label(side,'Proporsi data uji',10,True).pack(fill='x',pady=(9,0)); self.testbox=ttk.Combobox(side,textvariable=self.testvar,values=['20%','25%','30%'],state='readonly'); self.testbox.pack(fill='x',pady=3); self.label(side,'02  Pilih fitur training',14,True,PLUM).pack(fill='x',pady=(9,4)); self.checks=[]
        for f in FEATURES:
            c=ttk.Checkbutton(side,text=LABELS[f],variable=self.vars[f]); c.pack(anchor='w',pady=1); self.checks.append(c)
        r=ttk.Frame(side); r.pack(fill='x',pady=5); self.allbutton=ttk.Button(r,text='Semua',command=lambda:self.select_features(True)); self.allbutton.pack(side='left',fill='x',expand=True); self.nonebutton=ttk.Button(r,text='Kosongkan',command=lambda:self.select_features(False)); self.nonebutton.pack(side='left',fill='x',expand=True,padx=(5,0)); self.label(side,'Target: Survived (0 / 1)\nRandom seed: 42 · stratified split',9,fg=MUTED,justify='left').pack(fill='x'); bind_wheel(self.side_canvas)
        self.label(main,size=11,bold=True,fg=PLUM,textvariable=self.configvar,wraplength=970).pack(fill='x',pady=(0,7)); self.tabs=ttk.Notebook(main); self.tabs.pack(fill='both',expand=True)
        self.evaltab=ttk.Frame(self.tabs,padding=12); self.cmtab=ttk.Frame(self.tabs,padding=12); self.simtab=ttk.Frame(self.tabs,padding=12); self.xaitab=ttk.Frame(self.tabs,padding=12); self.datatab=ttk.Frame(self.tabs,padding=12); self.histtab=ttk.Frame(self.tabs,padding=12)
        for tab,title in [(self.evaltab,'Evaluasi'),(self.cmtab,'Confusion Matrix'),(self.simtab,'Simulasi'),(self.xaitab,'Explainability global'),(self.datatab,'Data'),(self.histtab,'Riwayat eksperimen')]: self.tabs.add(tab,text=title)
        self.build_eval(); self.build_cm(); self.build_sim(); self.build_xai(); self.build_data(); self.build_history(); footer=tk.Frame(self,bg=PLUM,padx=16,pady=7); footer.pack(fill='x',side='bottom',before=body); self.label(footer,size=10,fg=WHITE,bg=PLUM,textvariable=self.status).pack(side='left',fill='x',expand=True)
    def select_features(self,v):
        for x in self.vars.values(): x.set(v)
    def make_fig(self,parent,figsize=(7,4)):
        fig=Figure(figsize=figsize,dpi=100,facecolor=WHITE,layout='constrained'); canvas=FigureCanvasTkAgg(fig,master=parent); canvas.get_tk_widget().pack(fill='both',expand=True); self.figures.append((fig,canvas)); return fig,canvas
    def placeholder(self,fig,canvas,txt):
        fig.clear(); ax=fig.add_subplot(111); ax.axis('off'); ax.text(.5,.5,txt,ha='center',va='center',color=MUTED,fontsize=11,wrap=True); canvas.draw_idle()
    def build_eval(self):
        self.label(self.evaltab,'Evaluasi pada data uji (holdout)',16,True,PLUM).pack(fill='x'); self.evalinfo=self.label(self.evaltab,'Hasil akan muncul setelah training.',10,fg=MUTED,wraplength=850,justify='left'); self.evalinfo.pack(fill='x',pady=(2,10)); cards=ttk.Frame(self.evaltab); cards.pack(fill='x');
        for i,(m,var) in enumerate(self.metricvars.items()):
            cards.columnconfigure(i%3,weight=1,uniform='metric'); p=tk.Frame(cards,bg=WHITE,padx=10,pady=4,highlightbackground=LINE,highlightthickness=1); p.grid(row=i//3,column=i%3,sticky='nsew',padx=3,pady=3); self.label(p,m,10,False,MUTED,WHITE).pack(fill='x'); self.label(p,size=19,bold=True,fg=PINK,bg=WHITE,textvariable=var).pack(fill='x')
        ttk.Button(self.evaltab,text='Lihat Confusion Matrix →',command=lambda:self.tabs.select(self.cmtab)).pack(anchor='e',pady=(4,4))
        self.evalfig,self.evalcanvas=self.make_fig(self.evaltab,(8.8,4.4)); self.placeholder(self.evalfig,self.evalcanvas,'ROC Curve — latih model untuk melihat hasil'); self.label(self.evaltab,'Kelas positif = 1 (selamat). Ambang klasifikasi = 0,50. ROC-AUC memakai probabilitas.',9,fg=MUTED,wraplength=900,justify='left').pack(fill='x',pady=(4,0),side='bottom',before=self.evalcanvas.get_tk_widget())
    def build_cm(self):
        self.label(self.cmtab,'Confusion Matrix',16,True,PLUM).pack(fill='x')
        self.cminfo=self.label(self.cmtab,'Latih model untuk melihat hasil klasifikasi.',10,fg=MUTED,wraplength=500,justify='left')
        self.cminfo.pack(fill='x',pady=(3,8))
        self.cmsummary=self.label(self.cmtab,'',10,True,PLUM,wraplength=500,justify='left')
        self.cmsummary.pack(side='bottom',fill='x',pady=(6,2))
        self.label(self.cmtab,'Persentase dihitung per baris (kelas aktual). Ungu = benar; pink = salah.',9,fg=MUTED,wraplength=500,justify='left').pack(side='bottom',fill='x',pady=(5,0))
        grid=tk.Frame(self.cmtab,bg=BG)
        grid.pack(fill='both',expand=True)
        grid.columnconfigure(0,weight=0)
        for j in (1,2): grid.columnconfigure(j,weight=1,uniform='cmcol')
        for i in (2,3): grid.rowconfigure(i,weight=1,uniform='cmrow')
        tk.Label(grid,text='KELAS PREDIKSI',bg=BG,fg=MUTED,font=('Segoe UI',10,'bold')).grid(row=0,column=1,columnspan=2,sticky='ew',pady=(0,3))
        tk.Label(grid,text='AKTUAL',bg=BG,fg=MUTED,font=('Segoe UI',9,'bold')).grid(row=1,column=0,padx=(0,6))
        for j,txt in enumerate(('0 · Tidak selamat','1 · Selamat')):
            tk.Label(grid,text=txt,bg=BG,fg=PLUM,font=('Segoe UI',10,'bold')).grid(row=1,column=j+1,sticky='ew',pady=(0,4))
        self.cmcells={}
        codes=(('TN','FP'),('FN','TP'))
        for i,txt in enumerate(('0 · Tidak\nselamat','1 · Selamat')):
            tk.Label(grid,text=txt,bg=BG,fg=PLUM,font=('Segoe UI',10,'bold'),justify='center').grid(row=i+2,column=0,sticky='ns',padx=(0,6))
            for j in range(2):
                bg,fg=('#E9D8F3',PLUM) if i==j else ('#FBE0EE','#912454')
                cell=tk.Frame(grid,bg=bg,highlightbackground=WHITE,highlightthickness=1)
                cell.grid(row=i+2,column=j+1,sticky='nsew',padx=3,pady=3)
                center=tk.Frame(cell,bg=bg)
                center.place(relx=.5,rely=.5,anchor='center')
                tk.Label(center,text=codes[i][j]+' · '+('Benar' if i==j else 'Salah'),bg=bg,fg=fg,font=('Segoe UI',10,'bold')).pack()
                count=tk.Label(center,text='—',bg=bg,fg=fg,font=('Segoe UI',23,'bold'))
                count.pack()
                pct=tk.Label(center,text='—',bg=bg,fg=fg,font=('Segoe UI',10))
                pct.pack()
                self.cmcells[i,j]=(count,pct)
        ttk.Button(self.cmtab,text='← Kembali ke ROC Curve',command=lambda:self.tabs.select(self.evaltab)).pack(anchor='w',pady=(5,0))
        self.render_cm(None)
    def render_cm(self,result):
        if result is None:
            self.cminfo.configure(text='Latih model untuk melihat hasil klasifikasi.')
            self.cmsummary.configure(text='TN: True Negative  |  FP: False Positive  |  FN: False Negative  |  TP: True Positive')
            for count,pct in self.cmcells.values():
                count.configure(text='—'); pct.configure(text='—')
            return
        cm=result['cm']; total=int(cm.sum()); correct=int(np.trace(cm))
        self.cminfo.configure(text=f"{result['name']} · {total} data uji · Ambang prediksi 50%")
        for (i,j),(count,pct) in self.cmcells.items():
            n=int(cm[i,j]); row_total=int(cm[i,:].sum())
            count.configure(text=str(n)); pct.configure(text=f'{n/row_total:.1%} dari aktual' if row_total else 'Tidak ada data aktual')
        self.cmsummary.configure(text=f'Prediksi benar: {correct}/{total} ({correct/total:.1%})  |  Salah: {total-correct}/{total} ({(total-correct)/total:.1%})')
    def build_sim(self):
        self.label(self.simtab,'Simulasi prediksi penumpang',16,True,PLUM).pack(fill='x'); self.label(self.simtab,'Ubah karakteristik penumpang lalu prediksi. Hanya fitur yang digunakan saat training yang berpengaruh.',10,fg=MUTED,wraplength=850,justify='left').pack(fill='x',pady=(2,6)); upper=ttk.Frame(self.simtab); upper.pack(fill='x'); form=ttk.Frame(upper); form.pack(side='left',fill='both',expand=True); result=tk.Frame(upper,bg=WHITE,padx=14,pady=14,highlightbackground=LINE,highlightthickness=1); result.pack(side='left',fill='both',expand=True,padx=(12,0)); self.entries={}
        for i,f in enumerate(FEATURES):
            self.label(form,LABELS[f],9).grid(row=i,column=0,sticky='w',pady=2,padx=(0,8)); vals={'Pclass':['1','2','3',''],'Sex':['female','male',''],'Embarked':['S','C','Q','']}.get(f); w=ttk.Combobox(form,textvariable=self.passvars[f],values=vals,state='readonly',width=16) if vals is not None else ttk.Entry(form,textvariable=self.passvars[f],width=18); w.grid(row=i,column=1,sticky='ew',pady=2); self.entries[f]=w
        form.columnconfigure(1,weight=1); btn=ttk.Frame(form); btn.grid(row=7,column=0,columnspan=2,sticky='ew',pady=5); self.predictbutton=ttk.Button(btn,text='Prediksi & jelaskan',style='Primary.TButton',command=self.start_predict,state='disabled'); self.predictbutton.pack(side='left',expand=True,fill='x'); self.passreset=ttk.Button(btn,text='Reset',command=self.reset_passenger); self.passreset.pack(side='left',padx=(5,0)); self.label(result,'HASIL PREDIKSI',10,True,MUTED,WHITE).pack(fill='x'); self.label(result,size=24,bold=True,fg=PINK,bg=WHITE,textvariable=self.predvar,wraplength=320,justify='left').pack(fill='x',pady=12); self.label(result,size=11,fg=INK,bg=WHITE,textvariable=self.probvar,wraplength=340,justify='left').pack(fill='x'); self.label(result,'Kosongkan nilai untuk memakai imputasi training. S = Southampton, C = Cherbourg, Q = Queenstown.',9,fg=MUTED,bg=WHITE,wraplength=330,justify='left').pack(fill='x',pady=(12,0)); self.label(self.simtab,'Explainability individual • Shapley values',13,True,PLUM).pack(fill='x',pady=(9,0)); self.label(self.simtab,size=9,fg=MUTED,textvariable=self.localvar,wraplength=860,justify='left').pack(fill='x'); self.localfig,self.localcanvas=self.make_fig(self.simtab,(7,2.5)); self.placeholder(self.localfig,self.localcanvas,'Kontribusi tiap fitur terhadap probabilitas selamat'); self.label(self.simtab,'Kontribusi positif menaikkan prediksi; negatif menurunkannya. Ini penjelasan model, bukan hubungan sebab-akibat.',9,fg=MUTED,wraplength=880,justify='left').pack(fill='x',side='bottom',before=self.localcanvas.get_tk_widget())
    def build_xai(self):
        self.label(self.xaitab,'Fitur apa yang penting bagi model?',16,True,PLUM).pack(fill='x'); self.label(self.xaitab,'Permutation importance: perubahan ROC-AUC data uji setelah nilai satu fitur diacak (10 pengulangan).',10,fg=MUTED,wraplength=850,justify='left').pack(fill='x',pady=5); self.globalfig,self.globalcanvas=self.make_fig(self.xaitab); self.placeholder(self.globalfig,self.globalcanvas,'Latih model untuk melihat feature importance.'); self.globaltext=self.label(self.xaitab,'',10,fg=MUTED,wraplength=850,justify='left'); self.globaltext.pack(fill='x',pady=6,before=self.globalcanvas.get_tk_widget()); self.label(self.xaitab,'Catatan: skor negatif mungkin terjadi. Fitur yang berkorelasi dapat berbagi pengaruh. Importance tidak menunjukkan arah pengaruh atau kausalitas; lihat simulasi individual untuk arah kontribusi.',10,fg=MUTED,wraplength=850,justify='left').pack(fill='x',side='bottom',before=self.globalcanvas.get_tk_widget())
    def tree(self,parent,cols,widths,height=12):
        fr=ttk.Frame(parent); fr.pack(fill='both',expand=True); tree=ttk.Treeview(fr,columns=cols,show='headings',height=height); y=ttk.Scrollbar(fr,orient='vertical',command=tree.yview); x=ttk.Scrollbar(fr,orient='horizontal',command=tree.xview); tree.configure(yscrollcommand=y.set,xscrollcommand=x.set); tree.grid(row=0,column=0,sticky='nsew'); y.grid(row=0,column=1,sticky='ns'); x.grid(row=1,column=0,sticky='ew'); fr.rowconfigure(0,weight=1); fr.columnconfigure(0,weight=1); tree.tag_configure('odd',background='#FBF2F8');
        for c,w in zip(cols,widths): tree.heading(c,text=c); tree.column(c,width=w,minwidth=60,anchor='center')
        return tree
    def build_data(self):
        self.label(self.datatab,'Data understanding',16,True,PLUM).pack(fill='x'); self.data_summary=self.label(self.datatab,'',10,fg=MUTED,wraplength=850,justify='left'); self.data_summary.pack(fill='x',pady=5); self.missinglabel=self.label(self.datatab,'',10,fg=MUTED,wraplength=850,justify='left'); self.missinglabel.pack(fill='x',pady=4); self.datatree=self.tree(self.datatab,['Survived']+FEATURES,[85,75,90,75,75,75,90,95]); self.label(self.datatab,'Pratinjau 100 baris. Imputasi dan encoding dipelajari hanya dari data training. Name, Ticket, Cabin, PassengerId tidak digunakan.',9,fg=MUTED,wraplength=850,justify='left').pack(fill='x',pady=4)
    def build_history(self):
        self.label(self.histtab,'Bandingkan eksperimen',16,True,PLUM).pack(fill='x'); self.label(self.histtab,'Latih model beberapa kali dengan algoritma atau fitur berbeda. Gunakan proporsi data uji yang sama untuk perbandingan lebih adil.',10,fg=MUTED,wraplength=850,justify='left').pack(fill='x',pady=5); self.histtree=self.tree(self.histtab,['Model','Fitur','Test','Accuracy','F1','ROC-AUC'],[160,250,65,80,80,85]); ttk.Button(self.histtab,text='Ekspor riwayat CSV',command=self.export_history).pack(anchor='w',pady=5); self.label(self.histtab,'Eksperimen ulang pada test set yang sama dapat menyebabkan optimisme seleksi model. Untuk kesimpulan final gunakan data uji independen atau nested cross-validation.',9,fg=MUTED,wraplength=850,justify='left').pack(fill='x')
    def dataset_info(self):
        d=self.data; self.sourcevar.set(f'{self.source}\n{len(d)} penumpang · {int(d.Survived.sum())} selamat'); self.data_summary.configure(text=f'{self.source} | {len(d)} baris | Selamat: {int(d.Survived.sum())} ({d.Survived.mean():.1%}) | Tidak selamat: {int((1-d.Survived).sum())}'); self.missinglabel.configure(text='Missing values: '+', '.join(f'{f}: {d[f].isna().sum()}' for f in FEATURES)); self.datatree.delete(*self.datatree.get_children());
        for i,row in enumerate(d.head(100).itertuples(index=False,name=None)): self.datatree.insert('', 'end',values=[('—' if pd.isna(v) else v) for v in row],tags=('odd',) if i%2 else ())
    def clear_result(self):
        self.result=None; self.configvar.set('Belum ada model yang dilatih'); self.predictbutton.configure(state='disabled'); self.predvar.set('—'); self.probvar.set('Latih model terlebih dahulu.'); self.localvar.set('Jalankan simulasi untuk melihat kontribusi fitur.'); self.evalinfo.configure(text='Hasil akan muncul setelah training.'); self.globaltext.configure(text='');
        for v in self.metricvars.values(): v.set('—')
        self.render_cm(None)
        for fig,can,txt in [(self.evalfig,self.evalcanvas,'ROC Curve — latih model untuk melihat hasil'),(self.globalfig,self.globalcanvas,'Latih model untuk melihat feature importance.'),(self.localfig,self.localcanvas,'Kontribusi tiap fitur terhadap probabilitas selamat')]: self.placeholder(fig,can,txt)
    def set_data(self,d,source):
        self.data=validate_data(d); self.source=source; self.history=[]; self.histtree.delete(*self.histtree.get_children()); self.clear_result(); self.dataset_info(); self.status.set('Dataset siap. Klik tombol Latih & evaluasi model di kanan atas.')
    def open_data(self):
        p=filedialog.askopenfilename(filetypes=[('CSV','*.csv')]);
        if p:
            try: self.set_data(pd.read_csv(p),Path(p).name)
            except Exception as e: messagebox.showerror('Dataset tidak valid',str(e))
    def reset_data(self): self.set_data(load_builtin(),'Dataset Titanic bawaan')
    def set_busy(self,busy):
        self.busy=busy; state='disabled' if busy else 'normal'
        for w in [self.loadbutton,self.resetbutton,self.trainbutton,self.allbutton,self.nonebutton,self.passreset,*self.checks]: w.configure(state=state)
        for w in [self.modelbox,self.testbox]: w.configure(state='disabled' if busy else 'readonly')
        self.predictbutton.configure(state='normal' if not busy and self.result is not None else 'disabled')
        for f,w in self.entries.items():
            w.configure(state='disabled' if busy or (self.result is not None and f not in self.result['features']) else ('readonly' if f in CATEGORICAL else 'normal'))
    def work(self,kind,fn):
        self.set_busy(True)
        def runner():
            try: self.events.put((kind,fn(),None))
            except Exception as e: self.events.put((kind,None,str(e)))
        threading.Thread(target=runner,daemon=True).start()
    def poll(self):
        try:
            while True:
                kind,value,error=self.events.get_nowait(); self.set_busy(False)
                if error: self.status.set('Gagal: '+error); messagebox.showerror('Terjadi kesalahan',error)
                elif kind=='train': self.show_result(value)
                else: self.show_prediction(*value)
        except queue.Empty: pass
        self.after(100,self.poll)
    def start_train(self):
        fs=[f for f in FEATURES if self.vars[f].get()]; name=self.modelvar.get(); size=int(self.testvar.get().rstrip('%'))/100
        if not fs: messagebox.showwarning('Fitur kosong','Pilih minimal satu fitur.'); return
        self.status.set('Melatih model, mengevaluasi data uji dan menghitung feature importance…'); d=self.data.copy(); self.work('train',lambda:train_model(d,fs,name,size))
    def show_result(self,r):
        self.result=r; self.predictbutton.configure(state='normal'); self.configvar.set(f"Model aktif: {r['name']}  |  {len(r['features'])} fitur  |  {len(r['Xte'])} data uji"); self.evalinfo.configure(text=f"Training: {len(r['Xtr'])} | Test: {len(r['Xte'])} | Baseline kelas mayoritas (test): {r['baseline_test']:.1%}\nFitur aktif: {', '.join(r['features'])}")
        for m,v in r['metrics'].items(): self.metricvars[m].set(f'{v:.3f}' if m=='ROC-AUC' else f'{v:.1%}')
        self.evalfig.clear(); roc=self.evalfig.add_subplot(111)
        fpr,tpr,_=roc_curve(r['yte'],r['prob']); auc=r['metrics']['ROC-AUC']; roc.plot(fpr,tpr,color=PINK,lw=3,label=f"AUC = {auc:.3f}",solid_capstyle='round'); roc.fill_between(fpr,tpr,alpha=.12,color=PINK)
        roc.plot([0,1],[0,1],'--',color=MUTED,alpha=.65,lw=1.7,label='Tebakan acak')
        roc.set_xlim(0,1); roc.set_ylim(0,1.03); roc.set_xlabel('False Positive Rate',fontsize=11); roc.set_ylabel('True Positive Rate',fontsize=11); roc.set_title('ROC Curve',fontsize=15,fontweight='bold',color=PLUM,pad=10)
        roc.tick_params(labelsize=10); roc.grid(alpha=.18); roc.set_axisbelow(True); roc.set_xticks(np.linspace(0,1,6)); roc.set_yticks(np.linspace(0,1,6)); roc.spines['top'].set_visible(False); roc.spines['right'].set_visible(False)
        leg=roc.legend(loc='lower right',frameon=True,fancybox=True,framealpha=.95)
        leg.get_frame().set_edgecolor(LINE)
        self.evalcanvas.draw_idle()
        self.render_cm(r)
        self.globalfig.clear(); a=self.globalfig.add_subplot(111); order=np.argsort(r['importance']); v=r['importance'][order]; labels=[r['features'][i] for i in order]; a.barh(labels,v,xerr=r['spread'][order],color=[PURPLE if x>=0 else GOLD for x in v],alpha=.9,capsize=3); a.axvline(0,color=MUTED,lw=1); a.set_xlabel('Penurunan ROC-AUC setelah pengacakan (rata-rata ± SD)'); a.grid(axis='x',alpha=.15); a.set_axisbelow(True); self.globalcanvas.draw_idle(); i=int(np.argmax(r['importance'])); self.globaltext.configure(text=f"Skor terbesar: {r['features'][i]} ({r['importance'][i]:+.3f} ROC-AUC). Ini mengukur ketergantungan model pada fitur dalam data uji, bukan kepastian sebab-akibat.")
        for f,w in self.entries.items(): w.configure(state=('readonly' if f in CATEGORICAL else 'normal') if f in r['features'] else 'disabled')
        self.predvar.set('—'); self.probvar.set('Masukkan profil penumpang dan klik Prediksi & jelaskan.'); self.localvar.set('Model baru aktif. Jalankan simulasi kembali.'); self.placeholder(self.localfig,self.localcanvas,'Kontribusi tiap fitur terhadap probabilitas selamat'); self.history.append([r['name'],', '.join(r['features']),f"{len(r['Xte'])/len(self.data):.1%}",*[f"{r['metrics'][m]:.4f}" for m in ['Accuracy','F1-score','ROC-AUC']]]); self.histtree.insert('','end',values=self.history[-1]); self.tabs.select(self.evaltab); self.status.set('Training selesai. Buka Confusion Matrix, Simulasi, atau Explainability global.')
    def profile_changed(self,*args):
        if self.result is not None and self.predvar.get()!='—':
            self.predvar.set('—'); self.probvar.set('Profil berubah. Klik Prediksi & jelaskan.'); self.localvar.set('Jalankan kembali simulasi untuk profil baru.'); self.placeholder(self.localfig,self.localcanvas,'Kontribusi tiap fitur terhadap probabilitas selamat')
    def reset_passenger(self):
        for f,v in DEFAULT.items(): self.passvars[f].set(v)
    def start_predict(self):
        if not self.result or self.busy: return
        try: row=passenger_frame({f:v.get() for f,v in self.passvars.items()},self.result['features'])
        except ValueError as e: messagebox.showwarning('Input tidak valid',str(e)); return
        r=self.result; self.status.set('Menghitung prediksi dan kontribusi Shapley…'); self.work('predict',lambda:(row,*local_shapley(r,row)))
    def show_prediction(self,row,base,prob,phi):
        self.predvar.set('Selamat' if prob>=.5 else 'Tidak selamat'); self.probvar.set(f'P(selamat) = {prob:.1%}\nP(tidak selamat) = {1-prob:.1%}\nAmbang klasifikasi: 50%'); self.localvar.set(f'Baseline {base:.1%} + kontribusi {phi.sum():+.1%} = prediksi {prob:.1%}. Background: {len(self.result["background"])} baris training.'); self.localfig.clear(); a=self.localfig.add_subplot(111); order=np.argsort(np.abs(phi)); vals=phi[order]*100; features=self.result['features']; labels=[f"{features[i]} = {'kosong' if pd.isna(row.iloc[0][features[i]]) else row.iloc[0][features[i]]}" for i in order]; a.barh(labels,vals,color=[TEAL if x>=0 else PINK for x in vals]); a.axvline(0,color=MUTED,lw=1); a.set_xlabel('Kontribusi terhadap P(selamat), poin persentase'); lim=max(1,float(max(abs(vals))))*1.25; a.set_xlim(-lim,lim); a.grid(axis='x',alpha=.15); a.set_axisbelow(True)
        for j,v in enumerate(vals): a.annotate(f'{v:+.1f}',(v,j),xytext=(4 if v>=0 else -4,0),textcoords='offset points',ha='left' if v>=0 else 'right',va='center',fontsize=9)
        self.localcanvas.draw_idle(); self.status.set('Simulasi selesai. Penjelasan menunjukkan kontribusi fitur, bukan kausalitas.')
    def export_history(self):
        if not self.history: messagebox.showinfo('Riwayat','Latih model terlebih dahulu.'); return
        p=filedialog.asksaveasfilename(defaultextension='.csv',filetypes=[('CSV','*.csv')]);
        if p:
            try: pd.DataFrame(self.history,columns=['Model','Features','Test fraction','Accuracy','F1','ROC-AUC']).to_csv(p,index=False); self.status.set('Riwayat eksperimen disimpan.')
            except OSError as e: messagebox.showerror('Gagal menyimpan',str(e))

if __name__=='__main__':
    App().mainloop()
