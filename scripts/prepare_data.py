"""Importa os CSVs da aula a partir de pasta, ZIP ou download explícito."""

import argparse
from pathlib import Path, PurePosixPath
import tempfile
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_ID = "1aB3ACvT8kD7AINAkkUbYz9qherwLFd8z"
EXPECTED_FILES = (
    "mnist_train_small.csv",
    "mnist_test.csv",
    "imdb-reviews-pt-br.csv",
)
MAX_FILE_BYTES = 512 * 1024 * 1024


def _copy_stream(stream, destination: Path) -> bool:
    """Grava um novo CSV por arquivo temporário; preserva destinos existentes."""
    if destination.exists():
        print(f"Mantido: {destination.name} já existe.")
        return False
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as output:
            temporary = Path(output.name)
            total = 0
            while chunk := stream.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_FILE_BYTES:
                    raise ValueError("Um CSV excedeu o limite de 512 MiB para importação.")
                output.write(chunk)
        # link cria o destino sem substituir um arquivo que tenha surgido
        # durante a cópia; ambos estão no mesmo sistema de arquivos.
        try:
            destination.hardlink_to(temporary)
        except FileExistsError:
            print(f"Mantido: {destination.name} já existe.")
            return False
        print(f"Importado: {destination.name}")
        return True
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def import_zip(archive: Path, destination: Path) -> list[Path]:
    """Copia somente os CSVs esperados, sem extrair caminhos do ZIP."""
    if not zipfile.is_zipfile(archive):
        raise ValueError("O arquivo informado não é um ZIP válido.")
    destination.mkdir(parents=True, exist_ok=True)
    imported = []
    with zipfile.ZipFile(archive) as bundle:
        selected = {}
        for member in bundle.infolist():
            name = PurePosixPath(member.filename.replace("\\", "/")).name
            if member.is_dir() or name not in EXPECTED_FILES:
                continue
            if name in selected:
                raise ValueError(f"O ZIP contém mais de um arquivo chamado {name}.")
            if member.file_size > MAX_FILE_BYTES:
                raise ValueError(f"O arquivo {name} excede 512 MiB.")
            selected[name] = member
        if not selected:
            raise ValueError("O ZIP não contém os nomes de CSV esperados pela aula.")
        for name, member in selected.items():
            output = destination / name
            with bundle.open(member) as stream:
                _copy_stream(stream, output)
            imported.append(output)
    return imported


def import_directory(source: Path, destination: Path) -> list[Path]:
    if not source.is_dir():
        raise ValueError("A pasta de origem não existe.")
    destination.mkdir(parents=True, exist_ok=True)
    imported = []
    for name in EXPECTED_FILES:
        candidate = source / name
        if not candidate.is_file():
            continue
        with candidate.open("rb") as stream:
            _copy_stream(stream, destination / name)
        imported.append(destination / name)
    if not imported:
        raise ValueError("A pasta não contém os nomes de CSV esperados pela aula.")
    return imported


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="ZIP da aula já baixado.")
    source.add_argument("--source-dir", type=Path, help="Pasta com os CSVs, por exemplo sample_data.")
    source.add_argument("--download", action="store_true", help="Baixa explicitamente o ZIP do Google Drive.")
    parser.add_argument("--file-id", default=DEFAULT_DRIVE_ID, help="ID do ZIP no Google Drive.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/raw")
    args = parser.parse_args()
    try:
        if args.archive is not None:
            import_zip(args.archive, args.data_dir)
        elif args.source_dir is not None:
            import_directory(args.source_dir, args.data_dir)
        else:
            import gdown

            with tempfile.TemporaryDirectory(prefix="aula-rna-") as temporary:
                archive = Path(temporary) / "dataset.zip"
                result = gdown.download(id=args.file_id, output=str(archive), quiet=False)
                if result is None or not archive.is_file():
                    raise RuntimeError("Não foi possível baixar o arquivo do Drive.")
                import_zip(archive, args.data_dir)
    except Exception as error:
        print(f"Não foi possível preparar os dados: {error}")
        print("Confira o acesso ao link ou use --archive com uma cópia local.")
        return 1
    missing = [name for name in EXPECTED_FILES if not (args.data_dir / name).is_file()]
    if missing:
        print("Ainda faltam: " + ", ".join(missing))
        print("Consulte data/README.md para completar os arquivos necessários a cada notebook.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
