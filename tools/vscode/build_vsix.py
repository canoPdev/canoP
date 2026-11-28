# SPDX-FileCopyrightText: 2026 canoP authors
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Package the canoP studio VS Code extension as a .vsix (a zip archive),
without node or vsce.

    python3 build_vsix.py OUT.vsix [CANOP_STUDIO_SCRIPT]

CANOP_STUDIO_SCRIPT is written in the extension as the canop-studio script
to use when none is found in the workspace folders.
"""

import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
# package.nls*.json: the texts of package.json ("%key%"), in English and in French (VS Code chooses by its language)
FILES = ["package.json", "package.nls.json", "package.nls.fr.json", "extension.js", "media/canop.svg",
         "media/canop.png"]

CONTENT_TYPES = """<?xml version="1.0" encoding="utf-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension=".json" ContentType="application/json"/>
  <Default Extension=".js" ContentType="application/javascript"/>
  <Default Extension=".svg" ContentType="image/svg+xml"/>
  <Default Extension=".png" ContentType="image/png"/>
  <Default Extension=".vsixmanifest" ContentType="text/xml"/>
</Types>
"""

MANIFEST = """<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0" xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011"
                 xmlns:d="http://schemas.microsoft.com/developer/vsx-schema-design/2011">
  <Metadata>
    <Identity Language="en-US" Id="{name}" Version="{version}" Publisher="{publisher}"/>
    <DisplayName>{display}</DisplayName>
    <Description xml:space="preserve">{description}</Description>
    <Icon>extension/{icon}</Icon>
    <Properties>
      <Property Id="Microsoft.VisualStudio.Code.Engine" Value="{engine}"/>
    </Properties>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest" Path="extension/package.json" Addressable="true"/>
    <Asset Type="Microsoft.VisualStudio.Services.Icons.Default" Path="extension/{icon}" Addressable="true"/>
  </Assets>
</PackageManifest>
"""


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    script = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else ""
    with open(os.path.join(HERE, "package.json"), encoding="utf-8") as fd:
        pkg = json.load(fd)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("extension.vsixmanifest", MANIFEST.format(
            name=pkg["name"], version=pkg["version"], publisher=pkg["publisher"], display=pkg["displayName"],
            description=pkg["description"], engine=pkg["engines"]["vscode"], icon=pkg["icon"]))
        for rel in FILES:
            if rel.endswith(".png"):
                z.write(os.path.join(HERE, rel), "extension/" + rel)
                continue
            with open(os.path.join(HERE, rel), encoding="utf-8") as fd:
                text = fd.read()
            if rel == "extension.js":
                text = text.replace("__CANOP_STUDIO_SCRIPT__", json.dumps(script)[1:-1])
            z.writestr("extension/" + rel, text)
    print("canop-studio: %s written" % out)


if __name__ == "__main__":
    main()
