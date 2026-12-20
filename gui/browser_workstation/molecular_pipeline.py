"""Run the project's two-stage Gaussian workflow after xTB and CREST in WSL."""

import csv
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from ...calibration.dft_atom_mapping import read_fchk_geometry
from ...calibration.extract_dft import parse_gaussian_log
from ...quantum.atom_mapping import read_xyz_geometry, reference_to_geometry_matches


def _programs():
    if os.name != 'posix':
        raise RuntimeError('Run the workstation in Linux/WSL to use the molecular pipeline')
    local_path = os.pathsep.join((os.environ.get('PATH', ''), str(Path.home() / '.local/bin')))
    programs = {name: shutil.which(name, path=local_path) for name in ('xtb', 'crest', 'g16', 'formchk')}
    if programs['formchk'] is None and os.environ.get('g16root'):
        programs['formchk'] = shutil.which(
            'formchk', path=str(Path(os.environ['g16root']) / 'g16'),
        )
    missing = [name for name, program in programs.items() if program is None]
    if missing:
        raise RuntimeError('Unavailable in this WSL environment: ' + ', '.join(missing)
                           + '. Load the local Gaussian environment for g16 and formchk.')
    return programs


def _run(argv, directory, log_name, env, input_name=None):
    with (directory / log_name).open('wb') as log:
        if input_name is None:
            result = subprocess.run(argv, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, check=False)
        else:
            with (directory / input_name).open('rb') as source:
                result = subprocess.run(argv, cwd=directory, env=env, stdin=source,
                                        stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'{Path(argv[0]).name} exited with status {result.returncode}. See {log_name}.')


def _write_xyz(path, symbols, coordinates, comment):
    rows = [f'{symbol:<3} {x:16.8f} {y:16.8f} {z:16.8f}'
            for symbol, (x, y, z) in zip(symbols, coordinates, strict=True)]
    path.write_text('\n'.join([str(len(rows)), comment, *rows, '']), encoding='utf-8')


def _coordinates(path, expected, smiles):
    symbols, coordinates = read_xyz_geometry(path)
    if symbols != expected or not reference_to_geometry_matches(smiles, symbols, coordinates):
        raise ValueError(f'Geometry in {path.name} differs from the requested molecule')
    return coordinates


def _gaussian_input(symbols, coordinates, threads, memory_mb):
    rows = '\n'.join(f'{symbol:<3} {x:16.8f} {y:16.8f} {z:16.8f}'
                     for symbol, (x, y, z) in zip(symbols, coordinates, strict=True))
    resources = f'%nprocshared={threads}\n%mem={memory_mb}MB\n'
    return (
        resources + '%chk=opt_def2svp.chk\n'
        '# opt b3lyp/def2svp em=gd3bj scrf=(smd,solvent=dmf)\n\n'
        f'Geometry optimization from CREST\n\n1 1\n{rows}\n\n'
        '--Link1--\n' + resources
        + '%oldchk=opt_def2svp.chk\n%chk=p_def2tzvp.chk\n'
        '# p b3lyp/def2tzvp em=gd3bj scrf=(smd,solvent=dmf) guess=read geom=allcheck\n\n'
    )


def run_basic_pipeline(identity, directory, progress):
    """Run one +1 singlet in a new, task-owned directory."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    directory = Path(directory)
    smiles = identity['canonical_smiles']
    methods = {
        'preoptimization': 'GFN2-xTB tight with ALPB(DMF)',
        'conformer_search': 'CREST GFN2-xTB with ALPB(DMF)',
        'optimization': 'B3LYP-D3(BJ)/def2-SVP with SMD(DMF)',
        'single_point': 'B3LYP-D3(BJ)/def2-TZVP with SMD(DMF)',
    }
    report = {'mol_id': identity['mol_id'], 'charge': 1, 'multiplicity': 1, 'methods': methods,
              'completed': [], 'status': 'failed'}
    phase = 'preparing_geometry'
    try:
        programs = _programs()
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        threads = int(os.environ.get('POOL_BO_QUANTUM_THREADS', min(4, cpus)))
        memory_mb = int(os.environ.get('POOL_BO_GAUSSIAN_MEMORY_MB', '2048'))
        if not 1 <= threads <= cpus or memory_mb < 1:
            raise ValueError('Invalid local quantum thread or Gaussian memory setting')
        report['resources'] = {'threads': threads, 'gaussian_memory_mb': memory_mb}
        env = {**os.environ, 'OMP_NUM_THREADS': str(threads), 'OMP_MAX_ACTIVE_LEVELS': '1',
               'MKL_NUM_THREADS': str(threads), 'OPENBLAS_NUM_THREADS': '1'}
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or Chem.GetFormalCharge(mol) != 1 or len(Chem.GetMolFrags(mol)) != 1:
            raise ValueError('The basic pipeline needs one +1 cation')
        molecule = Chem.AddHs(mol)
        if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
            raise ValueError('The basic pipeline needs a closed-shell singlet')
        if (sum(atom.GetAtomicNum() for atom in molecule.GetAtoms()) - 1) % 2:
            raise ValueError('Odd electron count cannot use the +1 singlet template')
        embed = AllChem.ETKDGv3()
        embed.randomSeed = 42
        if AllChem.EmbedMolecule(molecule, embed) < 0:
            raise RuntimeError('Could not generate starting coordinates')
        symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
        directory.mkdir(parents=True, exist_ok=False)
        report['directory'] = str(directory)
        _write_xyz(directory / 'initial_structure.xyz', symbols, molecule.GetConformer().GetPositions(),
                   'RDKit ETKDGv3 initial structure')
        report['completed'].append(phase)

        phase = 'xtb_preopt'
        progress(phase)
        method = ['--gfn2', '--chrg', '1', '--uhf', '0', '--alpb', 'dmf']
        _run([programs['xtb'], 'initial_structure.xyz', *method, '--opt', 'tight'],
             directory, 'xtb_preopt.out', env)
        _coordinates(directory / 'xtbopt.xyz', symbols, smiles)
        if 'GEOMETRY OPTIMIZATION CONVERGED' not in (directory / 'xtb_preopt.out').read_text(encoding='utf-8', errors='replace'):
            raise RuntimeError('xTB optimization did not converge. See xtb_preopt.out.')
        report['completed'].append(phase)

        phase = 'crest'
        progress(phase)
        crest_dir = directory / 'crest'
        crest_dir.mkdir()
        shutil.copyfile(directory / 'xtbopt.xyz', crest_dir / 'xtbopt.xyz')
        _run([programs['crest'], 'xtbopt.xyz', *method, '-T', str(threads)],
             crest_dir, 'crest.out', env)
        if 'crest terminated normally' not in (crest_dir / 'crest.out').read_text(encoding='utf-8', errors='replace').lower():
            raise RuntimeError('CREST completion was not verified. See crest/crest.out.')
        selected = crest_dir / 'crest_best.xyz'
        if not selected.is_file():
            selected = crest_dir / 'crest_conformers.xyz'
        coordinates = _coordinates(selected, symbols, smiles)
        _write_xyz(directory / 'intermediate_structure.xyz', symbols, coordinates, f'First geometry from {selected.name}')
        report['crest_source'] = selected.name
        report['completed'].append(phase)

        phase = 'gaussian'
        progress(phase)
        (directory / 'job.gjf').write_text(
            _gaussian_input(symbols, coordinates, threads, memory_mb), encoding='utf-8',
        )
        gaussian_error = None
        with tempfile.TemporaryDirectory(prefix='pool-bo-gaussian-') as scratch:
            gaussian_env = {**env, 'GAUSS_SCRDIR': scratch}
            try:
                _run([programs['g16']], directory, 'job.log', gaussian_env, input_name='job.gjf')
            except RuntimeError as exc:
                gaussian_error = exc
        log = (directory / 'job.log').read_text(encoding='utf-8', errors='replace')
        optimization, terminated, single_point = log.partition('Normal termination of Gaussian')
        if not terminated or not all(mark in optimization for mark in ('Optimization completed.', 'Stationary point found.')):
            raise RuntimeError('Gaussian optimization completion was not verified. See job.log.')
        report['completed'].append('gaussian_optimization')
        if 'SCF Done:' not in single_point or 'Normal termination of Gaussian' not in single_point:
            raise RuntimeError('Gaussian single-point completion was not verified. See job.log.')
        report['completed'].append('gaussian_single_point')
        if gaussian_error:
            raise gaussian_error

        phase = 'extract_properties'
        progress(phase)
        _run([programs['formchk'], 'p_def2tzvp.chk', 'p_def2tzvp.fchk'], directory, 'formchk.log', env)
        fchk = read_fchk_geometry(directory / 'p_def2tzvp.fchk')
        if list(fchk.symbols) != symbols or not reference_to_geometry_matches(smiles, symbols, fchk.positions_angstrom):
            raise ValueError('The optimized checkpoint does not match the requested structure')
        props = parse_gaussian_log(str(directory / 'job.log'), single_point_only=True)
        keys = ('scf_energy_ha', 'homo_ha', 'lumo_ha', 'homo_ev', 'lumo_ev', 'gap_ev', 'dipole_debye')
        if any(key not in props or not math.isfinite(props[key]) for key in keys):
            raise ValueError('Gaussian single-point properties are incomplete')
        if not math.isclose(fchk.scf_energy_ha, props['scf_energy_ha'], rel_tol=0, abs_tol=1.0e-5):
            raise ValueError('The log and single-point checkpoint energies differ')
        values = {key: props[key] for key in keys}
        values['gap_ha'] = values['lumo_ha'] - values['homo_ha']
        _write_xyz(directory / 'final_structure.xyz', symbols, fchk.positions_angstrom,
                   'Optimized Gaussian geometry from the single-point checkpoint')
        with (directory / 'gaussian_properties.csv').open('w', encoding='utf-8', newline='') as output:
            row = {'mol_id': identity['mol_id'], **values}
            writer = csv.DictWriter(output, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        report['completed'].append(phase)
        report.update(status='complete', properties=values,
                      files=['job.log', 'final_structure.xyz', 'p_def2tzvp.fchk', 'gaussian_properties.csv'])
    except (OSError, RuntimeError, ValueError) as exc:
        report.update(status='partial' if report['completed'] else 'failed', failed_phase=phase, error=str(exc))
    return report
