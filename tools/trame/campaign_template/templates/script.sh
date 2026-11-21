{# Submission script of a canoP campaign: the same as canoP studio's, from the
   project document (key "launch", written by the studio at each submission). #}
{% extends base_script %}
{% block header %}
{# one run per script: its own execution settings (directives of the "run" operation of project.py,
   from the run's state point "launch", else the project document); the studio's #SBATCH lines
   follow, except those the run replaces #}
{% set op = operations|first %}
#!/bin/bash
#SBATCH --job-name="{{ id }}"
#SBATCH --ntasks={{ op.directives.canop_ntasks }}
{% if op.directives.canop_threads > 0 %}
#SBATCH --cpus-per-task={{ op.directives.canop_threads }}
{% endif %}
{% if op.directives.canop_gpus %}
{% if project.doc.launch.gpu_request == "gres" %}
#SBATCH --gres=gpu:{{ op.directives.canop_gpus }}
{% else %}
#SBATCH --gpus-per-task={{ op.directives.canop_gpus }}
{% endif %}
{% endif %}
{% if op.directives.canop_nodes %}
#SBATCH --nodes={{ op.directives.canop_nodes }}
{% endif %}
{% if op.directives.canop_time %}
#SBATCH --time={{ op.directives.canop_time }}
{% endif %}
{% if op.directives.canop_partition %}
#SBATCH --partition={{ op.directives.canop_partition }}
{% endif %}
#SBATCH --output=slurm-%j.out
{% for line in project.doc.launch.slurm_options.splitlines() %}
{% if not ((op.directives.canop_nodes and ("--nodes" in line or line.split()[1:2] == ["-N"]))
           or (op.directives.canop_time and ("--time" in line or line.split()[1:2] == ["-t"]))
           or (op.directives.canop_partition and ("--partition" in line or line.split()[1:2] == ["-p"]))) %}
{{ line }}
{% endif %}
{% endfor %}
{% endblock header %}
{% block project_header %}
{# no "set -u" (flow's default): the module scripts of Lmod read unset variables #}
set -e

cd {{ project.path|quote_argument }}

{% endblock project_header %}
{% block custom_content %}
{{ project.doc.launch.env_setup }}
{% endblock custom_content %}
