"""Интерактивная сборка карты CARLA UE5.8 из локального файла OSM."""

import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get("CARLA_WORKSPACE", r"Z:\LENCA"))
MAP_ROOT = "/Game/Carla/Maps/Twins"


def ask_path(label, default, valid, message):
    while True:
        hint = f" [{default}]" if default else ""
        answer = input(f"{label}{hint}: ").strip().strip('"')
        if answer or default:
            path = Path(answer or default).expanduser().resolve()
            if valid(path):
                return path
        print(message)


def osm_bounds(path):
    south, west, north, east = 90., 180., -90., -180.
    with path.open("rb") as source:
        iterator = ET.iterparse(source, events=("start", "end"))
        _, root = next(iterator)
        if root.tag != "osm":
            raise ValueError("Ожидается XML-файл OpenStreetMap с корнем <osm>.")
        bounds = None
        for event, elem in iterator:
            if event != "end" or elem.tag not in {"bounds", "node", "way", "relation"}:
                continue
            if elem.tag == "bounds":
                bounds = tuple(float(elem.attrib[k]) for k in ("minlat", "minlon", "maxlat", "maxlon"))
            if elem.tag == "node":
                lat, lon = float(elem.attrib["lat"]), float(elem.attrib["lon"])
                south, west = min(south, lat), min(west, lon)
                north, east = max(north, lat), max(east, lon)
            root.clear()
    if north < south or east < west:
        raise ValueError("В OSM нет узлов с координатами.")
    south, west, north, east = bounds or (south, west, north, east)
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise ValueError("Границы OSM должны образовывать прямоугольник ненулевой площади.")
    return south, west, north, east


def run(label, args, cwd, env, log_path, *, asset_total=None):
    print(f"\n{label}\nЖурнал {log_path}", flush=True)
    imported = 0
    with log_path.open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", bufsize=1,
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if asset_total is None:
                    print(line, end="", flush=True)
                elif "Interchange import completed" in line:
                    imported += 1
                    if imported == 1 or imported % 20 == 0 or imported == asset_total:
                        print(f"Меши в Unreal: {imported}/{asset_total}", flush=True)
                elif line.startswith("[bake_level]") or "LogPython: Error" in line:
                    print(line, end="", flush=True)
            code = process.wait()
    if code and asset_total is None:
        raise RuntimeError(f"Этап завершился с кодом {code}. Подробности в {log_path}")
    return code


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def main():
    print("OSM → CARLA · Unreal Engine 5.8")
    print("Enter принимает предложенный путь. Ctrl+C отменяет работу.\n")
    osm = ask_path("Файл .osm", None, lambda p: p.is_file() and p.suffix.lower() == ".osm",
                   "Укажите существующий файл .osm.")
    twin_checkout = Path(os.environ.get("TWINMODEL_DIR", ROOT / "vendor/carla-digitaltwins/TwinModel"))
    if not twin_checkout.is_dir() and "TWINMODEL_DIR" not in os.environ:
        twin_checkout = WORKSPACE.parent / "carla-digitaltwins-ue58-twins/TwinModel"
    twin = ask_path("Папка TwinModel", twin_checkout,
                    lambda p: (p / "ue/bake_level.py").is_file() and (p / "twinmodel/cli.py").is_file(),
                    "Нужна папка TwinModel из CARLA Digital Twins.")
    engine = ask_path("Корневая папка Unreal Engine", WORKSPACE / "UnrealEngine5_carla",
                      lambda p: all((p / f"Engine/Binaries/Win64/{exe}.exe").is_file()
                                    for exe in ("UnrealEditor", "UnrealEditor-Cmd")),
                      "Внутри должны быть Engine/Binaries/Win64/UnrealEditor*.exe.")
    project = ask_path("Папка проекта CarlaUnreal", WORKSPACE / "CarlaUE5/Unreal/CarlaUnreal",
                       lambda p: (p / "CarlaUnreal.uproject").is_file(),
                       "Укажите папку с CarlaUnreal.uproject.")
    output = ask_path("Папка результатов", ROOT / "build",
                      lambda p: not p.exists() or p.is_dir(), "Укажите папку для результатов.")
    default_name = re.sub(r"[^A-Za-z0-9]+", "_", osm.stem).strip("_") or "OSM"
    default_name = f"Twin_{default_name[:32]}"
    while True:
        name = input(f"Имя нового уровня [{default_name}]: ").strip() or default_name
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,47}", name):
            print("До 48 символов. Начните с латинской буквы, затем можно использовать цифры и _.")
            continue
        out = output / name
        map_dir = project / "Content/Carla/Maps/Twins" / name
        if out.exists() or map_dir.exists():
            print("Это имя уже занято. Введите новое имя уровня.")
            continue
        break

    bbox = osm_bounds(osm)
    print("Границы OSM (юг, запад, север, восток)", *bbox)
    choice = input("Профиль дорог: Enter — РФ, A — авто по региону [РФ]: ").strip().lower()
    profile = "auto" if choice in {"a", "а", "auto"} else "ru_dense"
    terrain = input("Загружать высоты Copernicus? [Д/н]: ").strip().lower() not in {"н", "нет", "n", "no"}
    env = os.environ.copy()
    carla_api = Path(env.get("CARLA_PYTHON_DIR", WORKSPACE / "PythonDeps/carla311"))
    if carla_api.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(carla_api), env.get("PYTHONPATH"))))
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPYCACHEPREFIX"] = str(output / ".cache/python")
    python = [sys.executable, "-X", "utf8"]
    preflight = ("import carla; from twinmodel.profiles import by_name; by_name('ru_dense'); "
                 "import twinmodel.cli")
    if subprocess.run([*python, "-c", preflight], cwd=twin, env=env).returncode:
        raise RuntimeError("Проверьте Python API CARLA, зависимости TwinModel и патч профиля ru_dense.")
    out.mkdir(parents=True, exist_ok=False)
    fixture = out / "osm.json"
    ue_dir = out / "ue"
    signals = ue_dir / "tl_signals.json"
    run("1/4 · Чтение локального OSM", [*python, str(ROOT / "osm_xml_to_fixture.py"), str(osm),
        str(fixture)], twin, env, out / "osm.log")
    build_args = [*python, "-m", "twinmodel", "build", "--fixture", str(fixture), "--bbox",
                  *(str(x) for x in bbox), "--name", name, "--out", str(out),
                  "--cache", str(output / ".cache/twinmodel"), "--profile", profile,
                  "--no-imagery", "--no-refine", "--quick"]
    if not terrain:
        build_args.append("--no-dem")
    run("2/4 · Дороги, рельеф и OpenDRIVE", build_args, twin, env, out / "build.log")
    run("3/4 · Экспорт мешей", [*python, "-m", "twinmodel", "bake-export", str(out), name],
        twin, env, out / "export.log")
    run("Размещение светофоров", [*python, str(twin / "tools/xodr_signals.py"),
        str(out / f"{name}.xodr"), str(signals), "--skip-unresolved"], twin, env, out / "lights.log")

    import_level(twin, engine, project, out, name, env)


def import_level(twin, engine, project, out, name, env):
    ue_dir = out / "ue"
    manifest = ue_dir / "manifest.json"
    signals = ue_dir / "tl_signals.json"
    report = ue_dir / "bake_report.json"
    map_dir = project / "Content/Carla/Maps/Twins" / name
    editor = engine / "Engine/Binaries/Win64/UnrealEditor.exe"
    commandlet = editor.with_name("UnrealEditor-Cmd.exe")
    uproject = project / "CarlaUnreal.uproject"
    script = [(twin / "ue/bake_level.py").as_posix(), "--manifest", manifest.as_posix(),
              "--name", name, "--python-bin", Path(sys.executable).as_posix(), "--uniform-ground",
              "--uniform-road", "--skip-nav-builders", "--preview-traffic-lights", signals.as_posix()]
    bake_log = out / "unreal-bake.log"
    asset_total = len(json.loads(manifest.read_text(encoding="utf-8"))["assets"])
    print(f"Редактор загрузит проект и импортирует меши ({asset_total}).")
    scratch = ROOT / ".cache"
    scratch.mkdir(exist_ok=True)
    # Unreal splits -script first and then parses Python arguments again.
    # Pass the paths via sys.argv so spaces survive both parsers.
    with tempfile.NamedTemporaryFile("w", dir=scratch, suffix=".py", prefix="osm_bake_",
                                     encoding="utf-8", delete=False) as launch:
        launcher = Path(launch.name)
        launch.write(f"import runpy, sys\nsys.argv = {ascii(script)}\n"
                     'runpy.run_path(sys.argv[0], run_name="__main__")\n')
    try:
        status = run("4/4 · Импорт и сохранение уровня",
                     [str(commandlet), str(uproject), "-run=pythonscript",
                      f"-script={launcher.as_posix()}", "-unattended", "-nosplash", "-nullrhi",
                      "-stdout", "-FullStdOutLogOutput", f"-abslog={bake_log}"],
                     project, env, out / "unreal-console.log", asset_total=asset_total)
    finally:
        launcher.unlink(missing_ok=True)
    package = f"{MAP_ROOT}/{name}/{name}"
    umap = map_dir / f"{name}.umap"
    saved = report.is_file() and json.loads(report.read_text(encoding="utf-8")).get("level_saved")
    if not saved or not umap.is_file():
        raise RuntimeError(f"Unreal не подтвердил сохранение уровня. Журнал {bake_log}")
    if status:
        print(f"Unreal вернул код {status}. Сохранение уровня подтверждено файлом .umap и отчётом.")
    command = (f"& {ps_quote(editor)} {ps_quote(uproject)} {ps_quote(package)} "
               "-unattended '-DDC=(ProjectPak,EnginePak,Local)'")
    (out / "open-editor.ps1").write_text(command + "\n", encoding="utf-8-sig")
    print(f"\nУровень сохранён\n{umap}\n\nКоманда для PowerShell\n{command}\n")
    print(f"Команда записана в {out / 'open-editor.ps1'}")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\nРабота отменена.")
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, KeyError, ET.ParseError, subprocess.CalledProcessError) as exc:
        print(f"\nСборка прервана. {exc}", file=sys.stderr)
        raise SystemExit(1)
