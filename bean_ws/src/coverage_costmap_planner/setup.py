from setuptools import setup
package_name = 'coverage_costmap_planner'
setup(
    name=package_name, version='0.1.0', packages=[package_name],
    data_files=[('share/ament_index/resource_index/packages',['resource/'+package_name]),
               ('share/'+package_name,['package.xml'])],
    install_requires=['setuptools'], zip_safe=True, maintainer='you',
    maintainer_email='you@example.com',
    description='Minimal probe: read Nav2 global costmap + TF pose.',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'essentials_probe = coverage_costmap_planner.essentials_probe:main',
        'coveragerunner_class = coverage_costmap_planner.coveragerunner_class:main',
        ]},
)
