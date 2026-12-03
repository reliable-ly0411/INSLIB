"""Fail closed if a heavy workflow regains an automatic entry point. AP_FLAKE8_CLEAN"""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads(Path(__file__).with_name('config.json').read_text())


class WorkflowPolicyTests(unittest.TestCase):
    def test_heavy_workflows_only_manual_or_reusable(self):
        for name in CONFIG['heavy_workflows']:
            with self.subTest(workflow=name):
                text = (ROOT / 'workflows' / name).read_text()
                block = re.search(r"^'?on'?\s*:[\s\S]*?(?=^[A-Za-z][A-Za-z_-]*:)", text, re.M).group()
                self.assertIn('workflow_dispatch:', block)
                for trigger in ('push:', 'pull_request:', 'schedule:', 'workflow_run:', 'release:', 'repository_dispatch:'):
                    self.assertNotIn(trigger, block)

    def test_automatic_recipes_reconstruct_pinned_source(self):
        for name in CONFIG['automatic_workflows']:
            text = (ROOT / 'workflows' / name).read_text()
            self.assertIn('workflow_call:', text)
            self.assertIn('RELEASE_MANIFEST: ${{ inputs.release_manifest }}', text)
            self.assertIn('python3 .github/release_policy/policy.py materialize', text)
            self.assertIn('ref: ${{ inputs.source_ref || github.sha }}', text)

    def test_ci_installs_and_reports_the_source_pinned_formatter(self):
        text = (ROOT / 'workflows/ci.yml').read_text()
        materialize = text.index('python3 .github/release_policy/policy.py materialize')
        install = text.index('          scripts/fetch_ci_clang_format.sh\n')
        report = text.index('          .tools/clang-format/clang_format/data/bin/clang-format --version')
        check = text.index('        run: make check-all')
        self.assertLess(materialize, install)
        self.assertLess(install, report)
        self.assertLess(report, check)
        self.assertNotRegex(text, r'build-essential[^\n]*\bclang-format\b')

    def test_sync_and_release_candidate_are_independent(self):
        text = (ROOT / 'workflows/sync-upstream.yml').read_text()
        self.assertIn('schedule:', text)
        self.assertIn('workflow_dispatch:', text)
        for forbidden in ('policy.py prepare', 'release-build.yml', 'workflow_run:', 'check-releases'):
            self.assertNotIn(forbidden, text)

        build = (ROOT / 'workflows/build-upstream-release.yml').read_text()
        events = build.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
        self.assertEqual(re.findall(r'^  ([A-Za-z_][A-Za-z0-9_-]*):', events, re.M), ['workflow_dispatch'])
        self.assertIn("if: needs.sync.outputs.build == 'true'", build)
        self.assertIn('retry_release_id:', build)
        self.assertNotIn('git fetch', build)
        self.assertNotIn('gh release', build)

    def test_publication_interface_does_not_rebuild_or_publish(self):
        text = (ROOT / 'workflows/promote-release.yml').read_text()
        self.assertIn('evidence.py verify', text)
        self.assertNotIn('materialize', text)
        self.assertNotIn('workflow_call:', text)
        self.assertIn('exit 1', text)

    def test_murmur_fixture_firmware_is_not_uploaded(self):
        path = ROOT / 'workflows/murmur.yml'
        if path.exists():
            text = path.read_text()
            self.assertIn('ci-only-not-a-secret', text)
            self.assertNotIn('upload-artifact', text)
            self.assertNotIn('gh release', text)

    def test_inherited_owner_guards_remain(self):
        for filename in ('release-exe.yml', 'release-pypi.yml'):
            path = ROOT / 'workflows' / filename
            if path.exists():
                self.assertIn("github.repository == 'jnz/INSLIB'", path.read_text())


if __name__ == '__main__':
    unittest.main()
