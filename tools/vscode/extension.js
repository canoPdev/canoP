// SPDX-FileCopyrightText: 2026 canoP authors
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// canoP studio in the VS Code activity bar: start the studio on the node
// (tools/trame/canop-studio --open, the same code as the MCP bridge of
// Claude Code) and open it in the Simple Browser.

const vscode = require("vscode");
const cp = require("child_process");
const fs = require("fs");
const path = require("path");

// replaced by build_vsix.py with the canop-studio script of the repository
const INSTALLED_SCRIPT = "__CANOP_STUDIO_SCRIPT__";

// texts in the language of VS Code: French as written in the code when it is French, else English
// (the texts of package.json are in package.nls.json and package.nls.fr.json)
const FRENCH = (vscode.env.language || "").toLowerCase().startsWith("fr");
const EN = {
  "tools/trame/canop-studio introuvable : réglez canopStudio.script":
    "tools/trame/canop-studio not found: set canopStudio.script",
  "En cours": "Running",
  "Arrêté": "Stopped",
  "Erreur": "Error",
  "Afficher": "Show",
  "Démarrer et afficher": "Start and show",
  "Arrêter": "Stop",
  "Journal": "Log",
  "canoP studio : démarrage…": "canoP studio: starting…",
  "canoP studio : ": "canoP studio: ",
  "canoP studio arrêté (les builds et runs déjà lancés continuent).":
    "canoP studio stopped (the builds and runs already started go on).",
  "canoP studio ne tournait pas.": "canoP studio was not running.",
  "canoP studio : pas encore de journal.": "canoP studio: no log yet.",
};

function tr(text) {
  return FRENCH ? text : (EN[text] || text);
}

function studioScript() {
  const configured = vscode.workspace.getConfiguration("canopStudio").get("script");
  const candidates = [];
  if (configured) candidates.push(configured);
  for (const folder of vscode.workspace.workspaceFolders || []) {
    candidates.push(path.join(folder.uri.fsPath, "tools", "trame", "canop-studio"));
    candidates.push(path.join(folder.uri.fsPath, "trame", "canop-studio"));
    candidates.push(path.join(folder.uri.fsPath, "canop-studio"));
  }
  candidates.push(INSTALLED_SCRIPT);
  return candidates.find((p) => p && fs.existsSync(p));
}

// run canop-studio with one of --open, --stop, --status; resolves its JSON
function runStudio(arg) {
  return new Promise((resolve) => {
    const script = studioScript();
    if (!script) {
      resolve({ ok: false, error: tr("tools/trame/canop-studio introuvable : réglez canopStudio.script") });
      return;
    }
    cp.execFile(script, [arg], { timeout: 180000, cwd: path.dirname(path.dirname(path.dirname(script))) },
      (err, stdout, stderr) => {
        const line = (stdout || "").trim().split("\n").pop();
        try {
          resolve(JSON.parse(line));
        } catch (e) {
          resolve({ ok: false, error: (stderr || stdout || String(err)).trim() });
        }
      });
  });
}

class Panel {
  constructor() {
    this.status = { running: false };
    this._emitter = new vscode.EventEmitter();
    this.onDidChangeTreeData = this._emitter.event;
  }

  async refresh() {
    this.status = await runStudio("--status");
    this._emitter.fire();
  }

  getTreeItem(item) {
    return item;
  }

  getChildren() {
    const s = this.status;
    const items = [];
    const state = new vscode.TreeItem(s.running ? tr("En cours") : tr("Arrêté"));
    state.iconPath = new vscode.ThemeIcon(s.running ? "pass-filled" : "circle-outline");
    state.description = s.running ? `port ${s.port}, pid ${s.pid}` : "";
    if (s.ok === false) {
      state.label = tr("Erreur");
      state.description = s.error;
      state.tooltip = s.error;
    }
    items.push(state);
    const add = (label, icon, command) => {
      const it = new vscode.TreeItem(label);
      it.iconPath = new vscode.ThemeIcon(icon);
      it.command = { command, title: label };
      items.push(it);
    };
    add(s.running ? tr("Afficher") : tr("Démarrer et afficher"), "play", "canopStudio.open");
    if (s.running) add(tr("Arrêter"), "debug-stop", "canopStudio.stop");
    add(tr("Journal"), "output", "canopStudio.log");
    return items;
  }
}

async function browserUrl(info) {
  // code-server: its port proxy; VS Code (Remote-SSH or local): let VS Code forward the port of the
  // studio, even when the studio found a code-server address
  if (info.url_code_server && vscode.env.remoteName !== "ssh-remote") return info.url_code_server;
  const uri = await vscode.env.asExternalUri(vscode.Uri.parse(info.url_direct));
  return uri.toString(true);
}

function activate(context) {
  const panel = new Panel();
  context.subscriptions.push(vscode.window.registerTreeDataProvider("canopStudio.panel", panel));

  context.subscriptions.push(vscode.commands.registerCommand("canopStudio.open", async () => {
    const info = await vscode.window.withProgress(
      { location: vscode.ProgressLocation.Notification, title: tr("canoP studio : démarrage…") },
      () => runStudio("--open"));
    await panel.refresh();
    if (!info.ok) {
      vscode.window.showErrorMessage(tr("canoP studio : ") + info.error);
      return;
    }
    await vscode.commands.executeCommand("simpleBrowser.show", await browserUrl(info));
  }));

  context.subscriptions.push(vscode.commands.registerCommand("canopStudio.stop", async () => {
    const out = await runStudio("--stop");
    await panel.refresh();
    if (!out.ok) vscode.window.showErrorMessage(tr("canoP studio : ") + out.error);
    else vscode.window.showInformationMessage(out.stopped_pid
      ? tr("canoP studio arrêté (les builds et runs déjà lancés continuent).")
      : tr("canoP studio ne tournait pas."));
  }));

  context.subscriptions.push(vscode.commands.registerCommand("canopStudio.log", async () => {
    const s = await runStudio("--status");
    const log = s.log || (process.env.WORKDIR
      ? path.join(process.env.WORKDIR, ".canop-studio", `studio-${require("os").hostname()}.log`)
      : null);
    if (!log || !fs.existsSync(log)) {
      vscode.window.showInformationMessage(tr("canoP studio : pas encore de journal."));
      return;
    }
    await vscode.window.showTextDocument(vscode.Uri.file(log), { preview: true });
  }));

  context.subscriptions.push(vscode.commands.registerCommand("canopStudio.refresh", () => panel.refresh()));
  panel.refresh();
  // keep the port / pid shown up to date (restarts, studio started by Claude Code)
  const timer = setInterval(() => panel.refresh(), 10000);
  context.subscriptions.push({ dispose: () => clearInterval(timer) });
}

function deactivate() {}

module.exports = { activate, deactivate };
