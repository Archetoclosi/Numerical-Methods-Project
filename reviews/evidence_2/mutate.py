import subprocess, pathlib, shutil, os
base=pathlib.Path('/tmp/nm-audit.F1TuSs')
root=base/'mutant'
shutil.copytree(base/'repo',root,ignore=shutil.ignore_patterns('.venv','__pycache__','.pytest_cache','results'),dirs_exist_ok=True)
py=str(base/'repo/.venv/bin/python')
mutations=[
 ('FR_diventa_GD','nmproj/methods/solvers.py',
  'cg_fr = _first_order(lambda g, go: float(g @ g) / float(go @ go))',
  'cg_fr = _first_order(lambda g, go: 0.0)'),
 ('Jacobiano_segno_errato','nmproj/problems/camera.py',
  'return -np.concatenate([d_point @ d_rot, d_point], axis=2).reshape(-1, 6)',
  'return np.concatenate([d_point @ d_rot, d_point], axis=2).reshape(-1, 6)'),
 ('AUC_pareggi_errati','nmproj/methods/reliability.py',
  '(np.cumsum(cnt) - (cnt - 1) / 2)[inv]', '(np.cumsum(cnt))[inv]'),
 ('Covarianza_piu_10_percento','nmproj/methods/reliability.py',
  'noise * np.sqrt(np.trace(cov[:3, :3]))','1.1 * noise * np.sqrt(np.trace(cov[:3, :3]))'),
]
for name,path,old,new in mutations:
    f=root/path; text=f.read_text(); assert old in text; f.write_text(text.replace(old,new))
    try:
        args=[py,'-m','pytest','-q']
        if name=='Jacobiano_segno_errato': args+=['tests/test_a1.py','-k','jacobian']
        if name=='AUC_pareggi_errati': args+=['tests/test_a6_a7.py','-k','auc']
        p=subprocess.run(args,cwd=root,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(base/'mpl')},text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (base/(name+'.txt')).write_text(p.stdout)
        print(name,'exit',p.returncode,'\n',p.stdout[-900:],flush=True)
    finally: f.write_text(text)
