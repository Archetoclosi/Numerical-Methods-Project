from tools.mutations import MUTATIONS,check
for m in MUTATIONS:
    if m[0] in ['CG-FR -> GD','cov uses full trace']:
        print(check(m),flush=True)
