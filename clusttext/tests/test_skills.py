import re

from clusttext.skills_install import install_skill, skill_path


def test_install_skill(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    destination = install_skill('claude')
    assert destination == tmp_path / '.claude' / 'skills' / 'clusttext'
    assert (destination / 'SKILL.md').is_file()


def test_files_in_skill_exist():
    texts = [path.read_text(encoding='utf-8') for path in skill_path().rglob('*.md')]
    names = {name for text in texts for name in re.findall(r'(?:references|examples)/\w+\.\w+', text)}
    files = {path.relative_to(skill_path()).as_posix() for path in skill_path().rglob('*') if path.suffix in ('.md', '.py')}
    assert names == files - {'SKILL.md'}
