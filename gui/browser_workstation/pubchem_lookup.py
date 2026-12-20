"""Explicit, bounded PubChem lookup; no scientific cache writes."""
import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


def valid_cas(value):
    if not isinstance(value, str) or not re.fullmatch(r'[1-9][0-9]{1,6}-[0-9]{2}-[0-9]', value):
        return False
    digits = value.replace('-', '')
    return sum(int(n)*i for i, n in enumerate(reversed(digits[:-1]), 1)) % 10 == int(digits[-1])


def lookup(smiles):
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError('Invalid SMILES')
    # Preserve charge, stereochemistry and counterions; never invent a salt.
    query = Chem.MolToSmiles(mol, isomericSmiles=True)
    request = Request('https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/synonyms/JSON',
        data=urlencode({'smiles': query}).encode('ascii'),
        headers={'Content-Type': 'application/x-www-form-urlencoded', 'Accept': 'application/json'})
    try:
        with urlopen(request, timeout=20) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError('PubChem response exceeds size limit')
        payload = json.loads(raw)
        records = payload['InformationList']['Information']
        matches = []
        for row in records:
            cid = row.get('CID')
            cas = sorted({s for s in row.get('Synonym', []) if valid_cas(s)})
            if cas and isinstance(cid, int) and cid > 0:
                matches.append({'cid': cid, 'cas': cas})
        return {'smiles': query, 'status': 'found' if matches else 'not_found', 'matches': matches}
    except HTTPError as error:
        if error.code == 404:
            return {'smiles': query, 'status': 'not_found', 'matches': []}
        raise RuntimeError(f'PubChem request failed (HTTP {error.code})') from None
    except (URLError, TimeoutError):
        raise RuntimeError('PubChem network request failed or timed out') from None
