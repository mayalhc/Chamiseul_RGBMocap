"""Fusion Capture in the desktop app: one button runs the whole fused pipeline."""
import json
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment
from PySide6.QtWidgets import QMessageBox

from .paths import ROOT


class FusionWorkspace:
    fusion_process = None

    def fusion_active(self):
        return self.model_choice.currentData() == 'exmr' and self.fusion_capture.isChecked()

    def fusion_changed(self, _checked):
        self.set_active_result(self.selected_result())

    def run_fusion(self):
        if self.busy or self.video_path is None:
            if self.video_path is None:
                self.choose_video()
            return
        if self.info is None or not self.video_readable:
            self.status.setText('Wait for the video preview to finish opening.')
            return
        if self.people_state is not None and not any(p.get('checked') for p in self.people_state.get('people', [])):
            self.fusion_notice('Check at least one person in the People list.')
            return
        if self.motion_fps.currentData() != 'default' or self.selected_interpolation():
            self.fusion_notice('Fusion Capture uses 30 fps motion without interpolation.')
            return
        first, end = self.processing_range()
        arguments = ['-I', '-X', 'utf8', '-u', '-B', str(ROOT / 'cli_boot.py'), 'fusion',
                     str(self.video_path), '--start', str(first), '--end', str(end), '--json',
                     '--face' if self.track_face.isChecked() else '--no-face',
                     '--correction' if self.motion_correction.isChecked() else '--no-correction']
        if self.workspace_root is not None:
            arguments += ['--project', str(self.workspace_root)]
        process = QProcess(self)
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert('RGB_MOCAP_HELD_LOCK', '1')
        environment.insert('PYTHONDONTWRITEBYTECODE', '1')
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(ROOT))
        self._fusion_output = b''
        self._fusion_cancelled = False
        process.readyReadStandardOutput.connect(self.fusion_standard_output)
        process.readyReadStandardError.connect(self.fusion_messages)
        process.finished.connect(self.fusion_finished)
        process.errorOccurred.connect(self.fusion_error)
        self.fusion_process = process
        self.stop_playback()
        self.busy = True
        self.progress.setRange(0, 0)
        self.status.setText('Fusion Capture: starting...')
        self.update_readiness()
        process.start(str(Path(sys.executable).with_name('python.exe')), arguments)

    def fusion_notice(self, text):
        # The status line alone is easy to miss after pressing Reconstruct 3D.
        self.status.setText(text)
        QMessageBox.warning(self, 'Fusion Capture', text)

    def fusion_standard_output(self):
        self._fusion_output += bytes(self.fusion_process.readAllStandardOutput())

    def fusion_messages(self):
        for line in bytes(self.fusion_process.readAllStandardError()).decode('utf-8', 'replace').splitlines():
            line = line.strip()
            if not line:
                continue
            self.log.append(line)
            if line.startswith('Fusion'):
                self.status.setText(line)

    def fusion_error(self, error):
        if error == QProcess.FailedToStart:
            self.fusion_finished(1)

    def cancel_fusion(self):
        process = self.fusion_process
        if process is None:
            return
        self._fusion_cancelled = True
        self.status.setText('Cancelling Fusion Capture...')
        # The stages are child processes of the runner, so end the whole tree.
        killer = QProcess(self)
        killer.finished.connect(killer.deleteLater)
        killer.start('taskkill', ['/PID', str(process.processId()), '/T', '/F'])

    def fusion_finished(self, code, *_):
        process, self.fusion_process = self.fusion_process, None
        if process is None:
            return
        self._fusion_output += bytes(process.readAllStandardOutput())
        process.deleteLater()
        self.busy = False
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        text = self._fusion_output.decode('utf-8', 'replace')
        try:
            result = json.loads(text[text.index('{'):])
        except ValueError:
            result = {}
        if self._fusion_cancelled:
            self.status.setText('Fusion Capture cancelled.')
        elif code or not result.get('ok'):
            self.fusion_notice('Fusion Capture failed: ' + result.get('error', 'see the log.'))
        else:
            self.load_project(Path(result['project']))
            self.set_active_result(result['result'])
            self.fusion_capture.setChecked(True)
            for name, why in result.get('skipped', {}).items():
                self.log.append(f'Fusion: {name} left out: {why}')
            skipped = ''.join(f' {name} left out (see the log).' for name in result.get('skipped', {}))
            self.status.setText('Fusion Capture done: ' + ' + '.join(result['models']) + '.' + skipped)
        self.update_readiness()
