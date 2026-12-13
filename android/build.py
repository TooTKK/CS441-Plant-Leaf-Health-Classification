"""Build the offline arm64 APK from Linux or WSL using Android SDK build tools."""
import csv
import hashlib
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
from zipfile import ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "android/app/src/main"
OUT = ROOT / "runs/android"
ASSETS = OUT / "assets"
SDK = Path(os.getenv("ANDROID_HOME", "/mnt/d/Android/Sdk"))
BT = SDK / "build-tools/35.0.0"
PLATFORM = SDK / "platforms/android-34/android.jar"
WIN = (BT / "aapt2.exe").exists()
JDK = Path(os.getenv("JAVA_HOME", "/mnt/c/Program Files/Android/Android Studio/jbr"))
ORT = OUT / "tools/ort.aar"


def arg(p):
    if not isinstance(p, Path):
        return p
    if WIN:
        return subprocess.check_output(["wslpath","-w",str(p.resolve())],text=True).strip()
    return str(p.resolve())


def run(exe, *args):
    tool = str(exe) + (".exe" if WIN else "")
    print(exe.name, flush=True)
    subprocess.run([tool, *map(arg, args)],check=True)


def assets():
    thumbs = {"391700427":"apple","415745484":"grape","546419635":"tomato",
              "313391895":"pair1","313391865":"pair2"}
    credits = ["Original iNaturalist photos used for local demonstration. Images are unchanged.\n"]
    for manifest in ("final_evaluation","paired_photos"):
        with (ROOT/"metadata"/(manifest+".csv")).open(encoding="utf-8-sig") as source:
            for r in csv.DictReader(source):
                pid=r["image_id"].split("_")[-1]
                if pid not in thumbs:
                    continue
                file=ROOT/r["relative_path"]
                assert hashlib.sha256(file.read_bytes()).hexdigest()==r["sha256"]
                name=thumbs.pop(pid)
                shutil.copyfile(file,ASSETS/(name+".jpg"))
                credits.append("\n".join((name.title(),r["attribution"],r["photo_page_url"],r["license_url"]))+"\n")
    assert not thumbs
    (ASSETS/"credits.txt").write_text("\n".join(credits))
    shutil.copyfile(ROOT/"scripts/leaf_results.html",ASSETS/"results.html")
    shutil.copyfile(ROOT/"data/dinov2_source/LICENSE",ASSETS/"dino-license.txt")
    for f in ("leaf.onnx","leaf.json","ort-license.txt","ort-notices.txt"):
        assert (ASSETS/f).is_file(),f


def build(b):
    assets()
    src = b/"src"
    shutil.copytree(APP, src)
    if hashlib.sha256(ORT.read_bytes()).hexdigest()!="82048d1f462218adae4ba76477089ab0ba76093d84f733540066db1a8ba6b827":
        raise ValueError("Unexpected ONNX Runtime Android 1.23.2")
    with ZipFile(ORT) as z:
        z.extract("classes.jar",b)
    for sub in ("java","classes","dex"):
        (b/sub).mkdir()
    run(BT/"aapt2","compile","--dir",src/"res","-o",b/"res.zip")
    run(BT/"aapt2","link","-I",PLATFORM,"--manifest",src/"AndroidManifest.xml",
        "--java",b/"java","-o",b/"base.apk",b/"res.zip")
    sources=sorted((src/"java").rglob("*.java"))+list((b/"java").rglob("*.java"))
    sep=";" if WIN else ":"
    cp=sep.join(map(arg,[PLATFORM,b/"classes.jar",BT/"core-lambda-stubs.jar"]))
    run(JDK/"bin/javac","-encoding","UTF-8","-source","8","-target","8","-classpath",cp,
        "-d",b/"classes",*sources)
    with ZipFile(b/"app.jar","w") as z:
        for f in (b/"classes").rglob("*.class"):
            z.write(f,f.relative_to(b/"classes").as_posix())
    java = JDK/"bin/java"
    run(java,"-cp",BT/"lib/d8.jar","com.android.tools.r8.D8","--min-api","28","--lib",PLATFORM,"--output",b/"dex",
        b/"app.jar",b/"classes.jar")
    with ZipFile(b/"base.apk","a",compression=ZIP_STORED) as apk, ZipFile(ORT) as z:
        apk.write(b/"dex/classes.dex","classes.dex")
        for f in sorted(ASSETS.iterdir()):
            if f.is_file():
                apk.write(f,"assets/"+f.name)
        for n in z.namelist():
            if n.startswith("jni/arm64-v8a/") and n.endswith(".so"):
                apk.writestr("lib/"+n[4:],z.read(n))
    run(BT/"zipalign","-P","16","4",b/"base.apk",b/"aligned.apk")
    keys=OUT/"local-signing"
    keys.mkdir(mode=0o700,exist_ok=True)
    key=keys/"leaf.p12"
    secret=keys/"pass"
    if not key.exists():
        if not secret.exists():
            secret.write_text(secrets.token_hex(24)+"\n");secret.chmod(0o600)
        run(JDK/"bin/keytool","-genkeypair","-keystore",key,"-alias","leafcheck","-keyalg","RSA",
            "-keysize","3072","-storetype","PKCS12","-storepass:file",secret,
            "-validity","3650","-dname","CN=LeafCheck Local Build")
        key.chmod(0o600)
    signer=BT/"lib/apksigner.jar"
    run(java,"-jar",signer,"sign","--ks",key,"--ks-pass","file:"+arg(secret),
        "--out",b/"LeafCheck.apk",b/"aligned.apk")
    run(java,"-jar",signer,"verify","--verbose",b/"LeafCheck.apk")
    run(BT/"zipalign","-c","-P","16","4",b/"LeafCheck.apk")
    dest=OUT/"LeafCheck.apk"
    shutil.copyfile(b/"LeafCheck.apk",dest)
    print(dest, dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    stage = os.getenv("LEAFCHECK_STAGE", str(OUT))
    if WIN and not str(stage).startswith("/mnt/"):
        raise ValueError("For Windows build tools, set LEAFCHECK_STAGE to a local Windows temp directory under /mnt/.")
    with tempfile.TemporaryDirectory(dir=stage, prefix="leafcheck-") as staging:
        build(Path(staging))
