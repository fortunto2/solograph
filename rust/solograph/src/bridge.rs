//! Russian to English for session search: a Russian question also looks for the
//! English words the same work is written in.
//!
//! Sessions mix both languages (a Russian chat full of English commands, error
//! messages and file names), and lexical search never crosses between them. A
//! third of agent searches were asked again within two minutes, often only in
//! the other language. kb_search closes this with the KB's alias table
//! (aliases.rs); sessions have no KB, so a small table of everyday work words
//! ships here, plus a transliteration for names ("Алиса" -> alis*, which finds
//! "Alice").
//!
//! One way only: aliases.rs measured that expanding English queries into
//! Russian documents pushed good hits out of the top 5.

use std::sync::LazyLock;

use crate::text::{fold, terms_of};

/// "русское слово = english words". One Russian word per line, matched by stem.
const TABLE: &str = "
сайт=site website
страница=page
звонок=call
созвон=call meeting
встреча=meeting
форма=form
письмо=email mail letter
почта=email mail
ключ=key
токен=token
пароль=password
ошибка=error bug
баг=bug
падает=crash fails
упал=crashed failed
ошибки=errors
запись=recording record
транскрипт=transcript
транскрипция=transcription
расшифровка=transcript
видео=video
ролик=video clip
картинка=image picture
изображение=image
фото=photo
музыка=music
песня=song
голос=voice
звук=audio sound
текст=text
статья=article
пост=post
блог=blog
реклама=ads advertising
объявление=ad
бюджет=budget
цена=price pricing
цены=prices pricing
стоимость=cost price
оплата=payment
платеж=payment
счет=invoice account
заказ=order
покупка=purchase
подписка=subscription
клиент=customer client
пользователь=user
аккаунт=account
логин=login
вход=login
регистрация=signup registration
база=database base
данные=data
таблица=table sheet
отчет=report
отчёт=report
план=plan
задача=task
задачи=tasks
проект=project
приложение=app application
программа=program
сервер=server
сеть=network
роутер=router
домен=domain
хостинг=hosting
деплой=deploy
выкатка=deploy release
релиз=release
запуск=launch
запустить=run start launch
сборка=build
тест=test
тесты=tests
проверка=check verification
проверить=check verify
поиск=search
найти=find search
искать=search
настройка=settings setup config
настройки=settings
конфиг=config
конфигурация=configuration
установка=install installation
установить=install
обновление=update
обновить=update upgrade
удалить=delete remove
добавить=add
создать=create
исправить=fix
исправление=fix
починить=fix
сломалось=broke broken
проблема=problem issue
решение=solution decision
решение=decision
идея=idea
дизайн=design
макет=layout mockup
лендинг=landing
редактор=editor
панель=panel dashboard
кнопка=button
меню=menu
экран=screen
окно=window
папка=folder
файл=file
ссылка=link url
скачать=download
загрузить=upload download
отправить=send
отправка=send sending
сообщение=message
чат=chat
телеграм=telegram
телега=telegram
почему=why
как=how
зачем=why
когда=when
где=where
скилл=skill
скил=skill
агент=agent
модель=model
промпт=prompt
контекст=context
память=memory
лимит=limit
лимиты=limits
кредиты=credits
расход=cost spend
расходы=costs spend
ускорить=speed faster optimize
скорость=speed performance
производительность=performance
безопасность=security
уязвимость=vulnerability
доступ=access
права=permissions rights
разрешение=permission
шифрование=encryption
резервная=backup
бэкап=backup
миграция=migration
перенос=migration move
ветка=branch
коммит=commit
репозиторий=repository repo
мердж=merge
пуш=push
библиотека=library
пакет=package
зависимость=dependency
версия=version
прошивка=firmware
устройство=device
устройства=devices
камера=camera
микрофон=microphone
экран=display
стрим=stream
трансляция=stream broadcast
вебинар=webinar
конференция=conference
презентация=presentation deck slides
питч=pitch
демо=demo
рилс=reels
сторис=stories
инстаграм=instagram
ютуб=youtube
фейсбук=facebook
гугл=google
вордпресс=wordpress
сториблок=storyblok
гитхаб=github
докер=docker
эппл=apple
айфон=iphone
мак=mac
компьютер=computer
ноутбук=laptop
телефон=phone
номер=number phone
карта=card map
виза=visa
билет=ticket
поездка=trip travel
перелет=flight
банк=bank
налог=tax
договор=contract agreement
лицензия=license
политика=policy
конфиденциальность=privacy
приватность=privacy
правила=rules
входящие=inbox incoming
исходящие=outbound outgoing
рассылка=newsletter mailing
лиды=leads
лид=lead
продажи=sales
маркетинг=marketing
конкурент=competitor
конкуренты=competitors
рынок=market
исследование=research
анализ=analysis
сравнение=comparison compare
обзор=review overview
отзыв=review feedback
оценка=evaluation score
метрика=metric
метрики=metrics
статистика=stats statistics
график=chart graph
расписание=schedule
календарь=calendar
напоминание=reminder
уведомление=notification
фильм=film movie
кадр=frame shot
монтаж=edit editing montage
нарезка=cut clip
субтитры=subtitles captions
перевод=translation translate
язык=language
русский=russian
английский=english
турецкий=turkish
";

/// A Russian stem key and the English words that stand for it.
static ENTRIES: LazyLock<Vec<(String, Vec<String>)>> = LazyLock::new(|| {
    TABLE
        .lines()
        .filter_map(|l| {
            let (ru, en) = l.split_once('=')?;
            let key = terms_of(ru).into_iter().next()?.0;
            Some((key, en.split_whitespace().map(str::to_string).collect()))
        })
        .collect()
});

/// Same word to the index: equal stems, or one a prefix of the other when the
/// shorter has 4+ letters and the tails differ by at most two ("звонок"/"звонк").
fn same(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (s, l) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    s.chars().count() >= 4 && l.starts_with(s) && l.chars().count() - s.chars().count() <= 2
}

fn is_cyrillic(word: &str) -> bool {
    word.chars().all(|c| ('а'..='я').contains(&c))
}

/// Latin spelling of a Russian name, as an English search would write it.
fn translit(word: &str) -> String {
    let mut out = String::new();
    for c in word.chars() {
        out.push_str(match c {
            'а' => "a",
            'б' => "b",
            'в' => "v",
            'г' => "g",
            'д' => "d",
            'е' | 'э' => "e",
            'ж' => "zh",
            'з' => "z",
            'и' | 'ы' => "i",
            'й' => "y",
            'к' => "k",
            'л' => "l",
            'м' => "m",
            'н' => "n",
            'о' => "o",
            'п' => "p",
            'р' => "r",
            'с' => "s",
            'т' => "t",
            'у' => "u",
            'ф' => "f",
            'х' => "h",
            'ц' => "c",
            'ч' => "ch",
            'ш' => "sh",
            'щ' => "sch",
            'ю' => "yu",
            'я' => "ya",
            _ => "",
        });
    }
    out
}

/// English words for one Russian query word (its stem key and the word as typed).
/// A capitalised word the table lacks is taken for a name and gets a
/// transliteration prefix; a long lowercase one would only add noise.
fn english_for(key: &str, word: &str, name: bool) -> Vec<String> {
    let mut found: Vec<String> = ENTRIES
        .iter()
        .filter(|(k, _)| same(k, key))
        .flat_map(|(_, en)| en.iter().cloned())
        .collect();
    if found.is_empty() && name && word.chars().count() >= 5 {
        let t = translit(key);
        if t.chars().count() >= 4 {
            found.push(t);
        }
    }
    found.dedup();
    found
}

/// The query's Russian words with their English counterparts, as two FTS5
/// expressions: every word required, each in either language; and any word, in
/// either. None when no word has a counterpart, so there is nothing new to ask.
pub fn expand(query: &str) -> Option<(String, String)> {
    let words: Vec<&str> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let (mut all, mut any): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let mut widened = false;
    for raw in words {
        let name = raw.chars().next().is_some_and(char::is_uppercase);
        let folded = fold(&raw.to_lowercase());
        let w = folded.as_str();
        let Some((key, term)) = terms_of(w).into_iter().next() else {
            continue;
        };
        let extra: Vec<String> = if is_cyrillic(w) {
            english_for(&key, w, name)
        } else {
            Vec::new()
        };
        let extra_terms: Vec<String> = extra
            .iter()
            .filter_map(|e| terms_of(e).into_iter().next().map(|(_, t)| t))
            .collect();
        widened |= !extra_terms.is_empty();
        let both = std::iter::once(term.clone())
            .chain(extra_terms.iter().cloned())
            .collect::<Vec<_>>();
        all.push(if both.len() > 1 {
            format!("({})", both.join(" OR "))
        } else {
            term
        });
        for t in both {
            if !any.contains(&t) {
                any.push(t);
            }
        }
    }
    widened.then(|| (all.join(" AND "), any.join(" OR ")))
}

#[cfg(test)]
mod tests {
    use super::{expand, translit};

    #[test]
    fn a_russian_word_is_also_searched_in_english() {
        let (all, any) = expand("звонок про сайт").unwrap();
        assert!(all.contains("(\"звонок\"* OR \"call\"*)"), "{all}");
        assert!(all.contains("\"site\"*"), "{all}");
        assert!(any.contains("\"websit\"*"), "{any}");
    }

    #[test]
    fn an_inflected_form_matches_by_stem() {
        let (_, any) = expand("в письме").unwrap();
        assert!(any.contains("\"email\""), "{any}");
    }

    #[test]
    fn a_name_is_transliterated_and_a_short_word_is_not() {
        assert_eq!(translit("алис"), "alis");
        let (_, any) = expand("Алиса сайт").unwrap();
        assert!(any.contains("\"ali\"*"), "{any}");
        // "да" or "мы" are not names; with nothing to add the query is left alone.
        assert!(expand("да мы").is_none());
    }

    #[test]
    fn english_and_unknown_queries_are_left_alone() {
        assert!(expand("landing page for example.com").is_none());
        assert!(expand("квантовая хромодинамика").is_none());
    }

    #[test]
    fn every_word_stays_required_in_the_all_expression() {
        let (all, _) = expand("ключ example").unwrap();
        assert_eq!(all.matches(" AND ").count(), 1, "{all}");
    }
}
