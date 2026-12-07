"""Exercise launch selection and build order without ROS or hardware access."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

from integration_core.config import read, validate
from integration_core.processes import LaunchProcesses
from integration_core.upstream import ROOT, NAV


class NavigationRefreshTests(unittest.TestCase):
    def test_planner_selection_retains_one_usb_and_measured_envelope(self):
        for planner, entry, overlay in (
            (None, 'start_wheeled_astar2d_navigation.sh', 'install_astar2d'),
            ('astar2d', 'start_wheeled_astar2d_navigation.sh', 'install_astar2d'),
            ('hybrid', 'start_wheeled_hybrid_navigation.sh', 'install_hybrid'),
        ):
            for dry in (False, True):
                with self.subTest(planner=planner, dry=dry), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary).resolve()
                    pcd = root/'map.pcd'
                    pcd.write_text('POINTS 1\nDATA ascii\n0 0 0\n')
                    config = read(ROOT/'config/integration.json')
                    config['map_path'] = str(pcd)
                    # Synthetic footprint only; never copied into real configuration.
                    config['navigation_envelope'] = {
                        'loaded_outline_xy_m': [[.40, .20], [.40, -.20], [-.20, 0]],
                        'clearance_margin_m': .02}
                    if planner is None:
                        config.pop('navigation_planner')
                    else:
                        config['navigation_planner'] = planner
                    processes = LaunchProcesses()
                    processes._start = Mock()
                    with patch('integration_core.upstream.ROOT', root), patch.dict(
                            os.environ, {'WHEELED_NAV_OVERLAY': '/stale/overlay'}):
                        processes.start_navigation(config, dry)
                    args, env = processes._start.call_args.args
                    self.assertEqual(args[:3], ['bash', str(NAV/'scripts'/entry),
                                               '--dry-run' if dry else '--motion'])
                    self.assertEqual(env['INTEGRATION_EXTERNAL_BRIDGE'], '1')
                    self.assertEqual(env['INTEGRATION_NAV_TOPIC'], '/integration/navigation_cmd_vel_raw')
                    self.assertEqual(env['WHEELED_NAV_OVERLAY'], str(NAV/overlay))
                    self.assertTrue(Path(env['WHEELED_BRIDGE_PATH']).is_file())
                    derived = yaml.safe_load((root/'runtime/transport_wheel_profile.yaml').read_text())
                    self.assertAlmostEqual(derived['wheeled_base']['planning_radius_override'],
                                           (.4**2+.2**2)**.5+.02)
                    self.assertIn('wheeled_config:='+str(root/'runtime/transport_wheel_profile.yaml'), args)

    def test_unknown_planner_is_rejected_before_launch(self):
        config = read(ROOT/'config/integration.json')
        config['navigation_planner'] = 'typo'
        self.assertTrue(any('navigation_planner' in e for e in validate(config)))
        processes = LaunchProcesses()
        processes._start = Mock()
        with patch('integration_core.processes.valid_pcd', return_value=True):
            with self.assertRaisesRegex(ValueError, 'navigation_planner'):
                processes.start_navigation(config, True)
        processes._start.assert_not_called()

    def test_build_orders_underlay_before_navigation_and_survey(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root/'scripts').mkdir()
            (root/'navigation/scripts').mkdir(parents=True)
            shutil.copy2(ROOT/'scripts/build_integration.sh', root/'scripts/build_integration.sh')
            expected = ['build_workspace.sh', 'build_wheeled_hybrid.sh',
                        'build_wheeled_astar2d.sh', 'build_wheeled_survey.sh']
            for name in expected:
                (root/'navigation/scripts'/name).write_text(
                    '#!/bin/bash\nprintf "%s\\n" "${BASH_SOURCE[0]##*/}" >> "$BUILD_TRACE"\n')
            trace = root/'trace'
            subprocess.run(['bash', str(root/'scripts/build_integration.sh')], check=True,
                           env={**os.environ, 'BUILD_TRACE': str(trace)})
            self.assertEqual(trace.read_text().splitlines(), expected)

    def test_runtime_sources_refreshed_overlay_before_python(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root/'scripts').mkdir()
            (root/'navigation/scripts').mkdir(parents=True)
            shutil.copy2(ROOT/'scripts/start_integration.sh', root/'scripts/start_integration.sh')
            for relative, label in (
                ('navigation/scripts/setup_environment.sh', 'underlay'),
                ('navigation/install_hybrid/local_setup.bash', 'hybrid'),
                ('navigation/install_astar2d/local_setup.bash', 'astar2d'),
            ):
                target = root/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text('printf "%s\\n" '+label+' >> "$START_TRACE"\n')
            executable = root/'python-stub'
            executable.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$START_TRACE"\n')
            executable.chmod(0o755)
            trace = root/'trace'
            subprocess.run(['bash', str(root/'scripts/start_integration.sh'), '--ros-preview'],
                           check=True, env={**os.environ, 'START_TRACE': str(trace),
                                            'INTEGRATION_PYTHON': str(executable)})
            self.assertEqual(trace.read_text().splitlines(),
                             ['underlay', 'hybrid', 'astar2d', str(root/'run_integration.py'), '--ros-preview'])


if __name__ == '__main__':
    unittest.main()
