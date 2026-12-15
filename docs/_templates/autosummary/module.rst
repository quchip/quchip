{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}
{%- if fullname in reference_extra_modules %}
   :members:
   :ignore-module-all:
{%- elif reference_names.get(fullname) %}
   :members: {{ (reference_names[fullname] | sort + attributes | default([])) | join(', ') }}
{%- endif %}

   {% block attributes %}
   {% if attributes %}
   .. rubric:: {{ _('Module Attributes') }}

   .. autosummary::
   {% for item in attributes %}
      {{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block functions %}
   {% if functions %}
   .. rubric:: {{ _('Functions') }}

   .. autosummary::
   {% for item in functions %}
      {{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block classes %}
   {% if classes %}
   .. rubric:: {{ _('Classes') }}

   .. autosummary::
   {% for item in classes %}
      {{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

   {% block exceptions %}
   {% if exceptions %}
   .. rubric:: {{ _('Exceptions') }}

   .. autosummary::
   {% for item in exceptions %}
      {{ item }}
   {%- endfor %}
   {% endif %}
   {% endblock %}

{% block modules %}
{% for item in modules if (fullname ~ '.' ~ item) in reference_modules %}
{%- if loop.first %}
.. rubric:: Modules

.. autosummary::
   :toctree:
   :template: autosummary/module.rst
   :recursive:
{%- endif %}
   {{ item }}
{%- endfor %}
{% endblock %}
