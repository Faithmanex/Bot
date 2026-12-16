import re

with open("LuxAlgo_SMC_PDF_Strategies.pine", "r", encoding="utf-8") as f:
    lines = f.readlines()

in_func = False
func_name = ''
local_vars = set()
errors = []

for idx, line in enumerate(lines, start=1):
    # Match start of function definition
    if re.match(r'^[a-zA-Z0-9_]+\s*\([^)]*\)\s*=>', line):
        in_func = True
        func_name = line.split('(')[0].strip()
        params = line[line.find('(')+1:line.find(')')].split(',')
        func_params = [p.strip().split()[-1] for p in params if p.strip()]
        local_vars = set(func_params)
        continue
    elif in_func and not line.startswith('    ') and line.strip() != '':
        in_func = False

    if in_func:
        # Detect any variable declaration: [var] [type] name = ...
        decl_match = re.search(r'^\s+(?:var(?:ip)?\s+)?(?:[a-zA-Z0-9_<>]+(?:\s+))?([a-zA-Z0-9_]+)\s*=', line)
        if decl_match:
            local_vars.add(decl_match.group(1))

        # Check for for loops: for [a, b] in ... or for a = ...
        loop_match = re.search(r'for\s+(?:\[([a-zA-Z0-9_,\s]+)\]|([a-zA-Z0-9_]+))\s+in', line)
        if loop_match:
            if loop_match.group(1):
                for v in loop_match.group(1).split(','):
                    local_vars.add(v.strip())
            if loop_match.group(2):
                local_vars.add(loop_match.group(2).strip())
        
        loop_match2 = re.search(r'for\s+([a-zA-Z0-9_]+)\s*=', line)
        if loop_match2:
            local_vars.add(loop_match2.group(1).strip())

        # Detect := reassignments to identifiers without dot notation
        for match in re.finditer(r'([a-zA-Z0-9_.]+)\s*:=', line):
            var_name = match.group(1)
            if '.' not in var_name and var_name not in local_vars:
                errors.append(f'Line {idx} in {func_name}: direct reassignment to non-local var `{var_name}`')

print(f'Validation complete. Errors found: {len(errors)}')
for e in errors:
    print(' ', e)
