// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#include "yuzu/construct_looks.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include <QApplication>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSaveFile>
#include <QTextStream>

#include "common/fs/path_util.h"
#include "yuzu/construct_backdrop.h"
#include "yuzu/glyph_ribbon.h"

namespace ConstructLooks {
namespace {

// The Construct theme's own colour for each role (what a look's colours replace).
const QColor kBackground{0x11, 0x1a, 0x1c};
const QColor kPanel{0x3d, 0x57, 0x53};
const QColor kText{0xec, 0xe2, 0xc6};
const QColor kAccent{0xc9, 0xa1, 0x4a};
const QColor kGlow{0x46, 0xe3, 0xbf};
constexpr qsizetype kMaxImageBytes = MaxImageBytes;
constexpr int kMaxItems = 64;
QString g_edit_request;

QString ColorName(const QColor& c) {
    return c.name(QColor::HexRgb);
}

QColor ReadColor(const QJsonObject& o, const char* key, const QColor& fallback) {
    const QColor c(o.value(QLatin1String(key)).toString());
    return c.isValid() ? c : fallback;
}

// Which role a colour of the Construct theme belongs to (nullptr = leave it alone).
const QColor* RoleAnchor(const QColor& c) {
    const double h = c.hslHueF() < 0 ? 0.0 : c.hslHueF() * 360.0;
    const double s = c.hslSaturationF();
    const double l = c.lightnessF();
    if (s > 0.35 && h >= 20 && h <= 55) {
        return &kAccent; // gold and bronze
    }
    if (s > 0.35 && h >= 140 && h <= 185 && l > 0.2) {
        return &kGlow; // teal glow
    }
    if (s > 0.6) {
        return nullptr; // status colours (orange, bright green) stay as they are
    }
    if (l < 0.13) {
        return &kBackground;
    }
    if (l < 0.42) {
        return &kPanel;
    }
    return &kText;
}

// Moves `c` from its role's anchor colour to the look's colour for that role, keeping how much
// lighter/darker and more/less saturated it was than the anchor.
QColor Recolor(const QColor& c, const Look& look) {
    const QColor* anchor = RoleAnchor(c);
    if (anchor == nullptr) {
        return c;
    }
    const QColor& target = anchor == &kBackground ? look.background
                           : anchor == &kPanel    ? look.panel
                           : anchor == &kText     ? look.text
                           : anchor == &kAccent   ? look.accent
                                                  : look.glow;
    if (target == *anchor) {
        return c;
    }
    const auto hue = [](const QColor& x) { return x.hslHueF() < 0 ? 0.0 : x.hslHueF(); };
    double h = hue(target) + (hue(c) - hue(*anchor));
    h -= std::floor(h);
    const double sat_scale = anchor->hslSaturationF() > 0.01
                                 ? c.hslSaturationF() / anchor->hslSaturationF()
                                 : 1.0;
    const double s = std::clamp(static_cast<double>(target.hslSaturationF()) * sat_scale, 0.0, 1.0);
    const double l = std::clamp(static_cast<double>(target.lightnessF()) +
                                    (static_cast<double>(c.lightnessF()) -
                                     static_cast<double>(anchor->lightnessF())),
                                0.0, 1.0);
    QColor out = QColor::fromHslF(static_cast<float>(h), static_cast<float>(s), static_cast<float>(l));
    out.setAlpha(c.alpha());
    return out;
}

QString RecolorStyleSheet(QString qss, const Look& look) {
    static const QRegularExpression hex{QStringLiteral("#([0-9a-fA-F]{6})\\b")};
    static const QRegularExpression rgba{
        QStringLiteral("rgba\\(\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*([^)]+)\\)")};
    QString out;
    out.reserve(qss.size());
    // hex colours
    qsizetype last = 0;
    for (auto it = hex.globalMatch(qss); it.hasNext();) {
        const auto m = it.next();
        out += qss.mid(last, m.capturedStart() - last);
        out += ColorName(Recolor(QColor(m.captured(0)), look));
        last = m.capturedEnd();
    }
    out += qss.mid(last);
    // rgba() colours (alpha kept as written)
    QString result;
    result.reserve(out.size());
    last = 0;
    for (auto it = rgba.globalMatch(out); it.hasNext();) {
        const auto m = it.next();
        result += out.mid(last, m.capturedStart() - last);
        const QColor c = Recolor(QColor(m.captured(1).toInt(), m.captured(2).toInt(), m.captured(3).toInt()), look);
        result += QStringLiteral("rgba(%1, %2, %3, %4)").arg(c.red()).arg(c.green()).arg(c.blue()).arg(m.captured(4).trimmed());
        last = m.capturedEnd();
    }
    result += out.mid(last);
    return result;
}

QString SafeFileName(QString name) {
    static const QRegularExpression bad{QStringLiteral("[\\\\/:*?\"<>|]")};
    name = name.trimmed().replace(bad, QStringLiteral("_"));
    if (name.isEmpty()) {
        name = QStringLiteral("look");
    }
    return name.left(60) + QString::fromLatin1(FileSuffix);
}

// The glyph alphabet has the letters A-Z (plus '-'), so messages keep only those and spaces.
QString CleanMessage(const QString& text) {
    QString out;
    for (const QChar c : text.toUpper()) {
        if ((c >= QLatin1Char('A') && c <= QLatin1Char('Z')) || c == QLatin1Char('-')) {
            out += c;
        } else if (c.isSpace() && !out.isEmpty() && !out.endsWith(QLatin1Char(' '))) {
            out += QLatin1Char(' ');
        }
    }
    return out.trimmed().left(60);
}

Look MakePreset(const char* name, const char* base, const char* bg, const char* panel,
                const char* text, const char* accent, const char* glow, const char* ribbon,
                bool ribbons = true) {
    Look l;
    l.name = QString::fromUtf8(name);
    l.author = QStringLiteral("Construct preset");
    l.base = QString::fromLatin1(base);
    l.background = QColor(QLatin1String(bg));
    l.panel = QColor(QLatin1String(panel));
    l.text = QColor(QLatin1String(text));
    l.accent = QColor(QLatin1String(accent));
    l.glow = QColor(QLatin1String(glow));
    l.ribbon_color = QColor(QLatin1String(ribbon));
    l.ribbons = ribbons;
    return l;
}

QList<Look> Presets() {
    QList<Look> p;
    // name, base theme, background, panels, text, accent, glow, glyph colour
    p << MakePreset("Construct", "construct", "#111a1c", "#3d5753", "#ece2c6", "#c9a14a", "#46e3bf", "#5ce8b0");
    p << MakePreset("Eden Classic Dark", "qdarkstyle", "#111a1c", "#3d5753", "#ece2c6", "#c9a14a", "#46e3bf", "#5ce8b0", false);
    p << MakePreset("Eden Classic Light", "default", "#111a1c", "#3d5753", "#ece2c6", "#c9a14a", "#46e3bf", "#5ce8b0", false);
    p << MakePreset("Midnight Blue", "qdarkstyle_midnight_blue", "#111a1c", "#3d5753", "#ece2c6", "#c9a14a", "#46e3bf", "#5ce8b0", false);
    p << MakePreset("Sheikah Blue", "construct", "#0d1520", "#2c4a66", "#dbe9ff", "#7fb8ff", "#39c0ff", "#5fd0ff");
    p << MakePreset("Crimson Forge", "construct", "#1a0d0d", "#5a2a2a", "#f4e2d8", "#e0a040", "#ff4a3d", "#ff6a4d");
    p << MakePreset("Royal Gold", "construct", "#15110a", "#4a3b22", "#fff2d0", "#ffd34d", "#ffb000", "#ffd34d");
    p << MakePreset("Forest", "construct", "#0c160e", "#2e4a30", "#e6f2dc", "#b8d46a", "#5ee07a", "#7ef08a");
    p << MakePreset("Ocean Deep", "construct", "#07141c", "#1d4656", "#d8f3ff", "#6fd3e0", "#2fe0ff", "#4fe8ff");
    p << MakePreset("Sunset", "construct", "#1c0f14", "#5c2f3f", "#ffe6d6", "#ff9e5e", "#ff5f8a", "#ffa070");
    p << MakePreset("Pastel Dream", "construct", "#1e1b2e", "#4d4470", "#fdf6ff", "#ffb3d9", "#b3e5ff", "#e0c3ff");
    p << MakePreset("Emerald Night", "construct", "#08120f", "#1f4a3c", "#e2fff3", "#d4b25a", "#2fffb0", "#2fffb0");
    p << MakePreset("Monochrome", "construct", "#121212", "#3a3a3a", "#eeeeee", "#bbbbbb", "#ffffff", "#dddddd");
    Look contrast = MakePreset("High Contrast", "construct", "#000000", "#4d4d4d", "#ffffff", "#ffff00", "#00ffff", "#00ffff");
    contrast.font_size = 11;
    p << contrast;
    Look quiet = MakePreset("Quiet (no glyphs)", "construct", "#111a1c", "#3d5753", "#ece2c6", "#c9a14a", "#46e3bf", "#5ce8b0", false);
    p << quiet;
    return p;
}

void EnsurePresets(const QString& dir) {
    // Written once; a preset the user deleted or changed is left as it is.
    const QString marker = dir + QStringLiteral("/.presets-v1");
    if (QFile::exists(marker)) {
        return;
    }
    for (Look look : Presets()) {
        look.file_name = SafeFileName(look.name);
        const QString path = dir + QLatin1Char('/') + look.file_name;
        if (!QFile::exists(path)) {
            WriteLookFile(look, path);
        }
    }
    QFile m(marker);
    if (m.open(QFile::WriteOnly)) {
        m.write("Construct preset looks were added to this folder.\n");
    }
}

// Old looks placed the text and logo with a word ("top-right"); items use a centre point.
QPointF LegacyPosition(const QString& position) {
    double x = 0.5;
    double y = 0.5;
    if (position.contains(QLatin1String("left"))) {
        x = 0.12;
    } else if (position.contains(QLatin1String("right"))) {
        x = 0.88;
    }
    if (position.startsWith(QLatin1String("top"))) {
        y = 0.12;
    } else if (position.startsWith(QLatin1String("bottom"))) {
        y = 0.88;
    }
    return {x, y};
}

QString CleanAnchor(const QString& anchor) {
    static const QStringList known{QStringLiteral("top-left"),    QStringLiteral("top"),
                                   QStringLiteral("top-right"),   QStringLiteral("left"),
                                   QStringLiteral("center"),      QStringLiteral("right"),
                                   QStringLiteral("bottom-left"), QStringLiteral("bottom"),
                                   QStringLiteral("bottom-right")};
    return known.contains(anchor) ? anchor : QString();
}

QString CleanFamily(QString family) {
    return family.remove(QLatin1Char('"')).remove(QLatin1Char(';')).remove(QLatin1Char('}')).remove(QLatin1Char('{')).left(80);
}

QJsonObject ElementToJson(const ElementStyle& e) {
    QJsonObject o;
    if (e.background.isValid()) o.insert(QStringLiteral("background"), ColorName(e.background));
    if (e.text.isValid()) o.insert(QStringLiteral("text"), ColorName(e.text));
    if (e.border.isValid()) o.insert(QStringLiteral("border_color"), ColorName(e.border));
    if (!e.font_family.isEmpty()) o.insert(QStringLiteral("font_family"), e.font_family);
    if (e.font_size > 0) o.insert(QStringLiteral("font_size"), e.font_size);
    if (e.bold >= 0) o.insert(QStringLiteral("bold"), e.bold == 1);
    if (e.border_width >= 0) o.insert(QStringLiteral("border_width"), e.border_width);
    if (e.corner_radius >= 0) o.insert(QStringLiteral("corner_radius"), e.corner_radius);
    if (e.padding >= 0) o.insert(QStringLiteral("padding"), e.padding);
    if (e.hidden) o.insert(QStringLiteral("hidden"), true);
    return o;
}

ElementStyle ElementFromJson(const QJsonObject& o) {
    ElementStyle e;
    e.background = ReadColor(o, "background", QColor());
    e.text = ReadColor(o, "text", QColor());
    e.border = ReadColor(o, "border_color", QColor());
    e.font_family = CleanFamily(o.value(QStringLiteral("font_family")).toString());
    e.font_size = std::clamp(o.value(QStringLiteral("font_size")).toInt(0), 0, 40);
    e.bold = o.contains(QStringLiteral("bold")) ? (o.value(QStringLiteral("bold")).toBool() ? 1 : 0) : -1;
    e.border_width = std::clamp(o.value(QStringLiteral("border_width")).toInt(-1), -1, 12);
    e.corner_radius = std::clamp(o.value(QStringLiteral("corner_radius")).toInt(-1), -1, 30);
    e.padding = std::clamp(o.value(QStringLiteral("padding")).toInt(-1), -1, 30);
    e.hidden = o.value(QStringLiteral("hidden")).toBool(false);
    return e;
}

QJsonObject ItemToJson(const LookItem& item) {
    QJsonObject o{{QStringLiteral("type"), item.kind == LookItem::Kind::Text ? QStringLiteral("text") : QStringLiteral("image")},
                  {QStringLiteral("x"), item.x},
                  {QStringLiteral("y"), item.y},
                  {QStringLiteral("rotation"), item.rotation},
                  {QStringLiteral("scale"), item.scale},
                  {QStringLiteral("opacity"), item.opacity},
                  {QStringLiteral("z"), item.z}};
    if (item.kind == LookItem::Kind::Text) {
        o.insert(QStringLiteral("text"), item.text);
        o.insert(QStringLiteral("color"), ColorName(item.color));
        o.insert(QStringLiteral("font_family"), item.font_family);
        o.insert(QStringLiteral("font_size"), item.font_size);
        o.insert(QStringLiteral("bold"), item.bold);
        o.insert(QStringLiteral("shadow"), item.shadow);
    } else {
        o.insert(QStringLiteral("image"), QString::fromLatin1(item.image.toBase64()));
    }
    if (!item.anchor.isEmpty()) {
        o.insert(QStringLiteral("anchor"), item.anchor);
    }
    return o;
}

std::optional<LookItem> ItemFromJson(const QJsonObject& o) {
    LookItem item;
    const QString type = o.value(QStringLiteral("type")).toString();
    if (type == QStringLiteral("text")) {
        item.kind = LookItem::Kind::Text;
        item.text = o.value(QStringLiteral("text")).toString().left(500);
        if (item.text.trimmed().isEmpty()) {
            return std::nullopt;
        }
        item.color = ReadColor(o, "color", item.color);
        item.font_family = CleanFamily(o.value(QStringLiteral("font_family")).toString());
        item.font_size = std::clamp(o.value(QStringLiteral("font_size")).toInt(item.font_size), 4, 200);
        item.bold = o.value(QStringLiteral("bold")).toBool(true);
        item.shadow = o.value(QStringLiteral("shadow")).toBool(true);
    } else if (type == QStringLiteral("image")) {
        item.kind = LookItem::Kind::Image;
        item.image = QByteArray::fromBase64(o.value(QStringLiteral("image")).toString().toLatin1());
        if (item.image.isEmpty() || item.image.size() > kMaxImageBytes) {
            return std::nullopt;
        }
    } else {
        return std::nullopt;
    }
    const auto num = [&o](const char* key, double fallback, double lo, double hi) {
        const double v = o.value(QLatin1String(key)).toDouble(fallback);
        return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
    };
    item.x = num("x", 0.5, -1.0, 2.0);
    item.y = num("y", 0.5, -1.0, 2.0);
    item.rotation = num("rotation", 0.0, -3600.0, 3600.0);
    item.scale = num("scale", 1.0, 0.02, 50.0);
    item.opacity = num("opacity", 1.0, 0.0, 1.0);
    item.z = std::clamp(o.value(QStringLiteral("z")).toInt(0), -1000, 1000);
    item.anchor = CleanAnchor(o.value(QStringLiteral("anchor")).toString());
    return item;
}

QString ReadResource(const QString& path) {
    QFile f(path);
    if (!f.open(QFile::ReadOnly | QFile::Text)) {
        return {};
    }
    QTextStream ts(&f);
    return ts.readAll();
}

} // namespace

QString FileNameFor(const QString& name) {
    return SafeFileName(name);
}

QString LooksDir() {
    const auto dir = Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "looks";
    const QString path = QString::fromStdString(Common::FS::PathToUTF8String(dir));
    QDir().mkpath(path);
    EnsurePresets(path);
    return path;
}

QList<Look> ListLooks() {
    QList<Look> looks;
    const QFileInfoList files = QDir(LooksDir()).entryInfoList(
        {QStringLiteral("*") + QString::fromLatin1(FileSuffix)}, QDir::Files, QDir::Name | QDir::IgnoreCase);
    for (const QFileInfo& file : files) {
        if (file.fileName().startsWith(QLatin1Char('.'))) {
            continue; // the editor's temporary preview
        }
        if (auto look = LoadLook(file.absoluteFilePath())) {
            looks.append(*look);
        }
    }
    return looks;
}

std::optional<Look> LoadLook(const QString& path) {
    QFile f(path);
    // looks can carry a background picture/GIF and a logo (base64), so allow up to 48 MB
    if (!f.open(QFile::ReadOnly) || f.size() > 48LL * 1024 * 1024) {
        return std::nullopt;
    }
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll());
    if (!doc.isObject() || doc.object().value(QStringLiteral("format")).toString() != QStringLiteral("construct-look")) {
        return std::nullopt;
    }
    const QJsonObject o = doc.object();
    Look look;
    look.name = o.value(QStringLiteral("name")).toString(look.name).left(80);
    look.author = o.value(QStringLiteral("author")).toString().left(80);
    look.base = o.value(QStringLiteral("base")).toString(look.base);
    const QJsonObject colors = o.value(QStringLiteral("colors")).toObject();
    look.background = ReadColor(colors, "background", look.background);
    look.panel = ReadColor(colors, "panel", look.panel);
    look.text = ReadColor(colors, "text", look.text);
    look.accent = ReadColor(colors, "accent", look.accent);
    look.glow = ReadColor(colors, "glow", look.glow);
    const QJsonObject ribbons = o.value(QStringLiteral("ribbons")).toObject();
    look.ribbons = ribbons.value(QStringLiteral("enabled")).toBool(true);
    look.ribbon_speed = std::clamp(ribbons.value(QStringLiteral("speed")).toDouble(26.0), 0.0, 400.0);
    look.ribbon_color = ReadColor(ribbons, "color", look.ribbon_color);
    look.ribbon_top = ribbons.value(QStringLiteral("top")).toBool(true);
    look.ribbon_bottom = ribbons.value(QStringLiteral("bottom")).toBool(true);
    look.secret_messages = ribbons.value(QStringLiteral("secret_messages")).toBool(true);
    const auto read_messages = [&ribbons](const char* key) {
        QStringList out;
        for (const auto& v : ribbons.value(QLatin1String(key)).toArray()) {
            const QString m = CleanMessage(v.toString());
            if (!m.isEmpty() && out.size() < 50) {
                out << m;
            }
        }
        return out;
    };
    look.top_messages = read_messages("top_messages");
    look.bottom_messages = read_messages("bottom_messages");
    const QJsonObject font = o.value(QStringLiteral("font")).toObject();
    look.font_family = font.value(QStringLiteral("family")).toString().left(80);
    look.font_size = std::clamp(font.value(QStringLiteral("size")).toInt(0), 0, 40);
    look.corner_radius = std::clamp(o.value(QStringLiteral("corner_radius")).toInt(-1), -1, 30);
    const QJsonObject backdrop = o.value(QStringLiteral("backdrop")).toObject();
    const auto read_image = [&backdrop](const char* key) {
        const QByteArray data = QByteArray::fromBase64(
            backdrop.value(QLatin1String(key)).toString().toLatin1());
        return data.size() <= kMaxImageBytes ? data : QByteArray{};
    };
    look.bg_image = read_image("image");
    look.bg_fit = backdrop.value(QStringLiteral("fit")).toString(look.bg_fit);
    look.bg_opacity = std::clamp(backdrop.value(QStringLiteral("opacity")).toInt(look.bg_opacity), 0, 100);
    if (o.contains(QStringLiteral("items"))) {
        for (const auto& v : o.value(QStringLiteral("items")).toArray()) {
            if (look.items.size() >= kMaxItems) {
                break;
            }
            if (auto item = ItemFromJson(v.toObject())) {
                look.items.append(*item);
            }
        }
    } else {
        // version 1 looks: one logo and one text, placed by a position word
        const QByteArray logo = read_image("logo");
        if (!logo.isEmpty()) {
            LookItem item;
            item.kind = LookItem::Kind::Image;
            item.image = logo;
            const QString position = backdrop.value(QStringLiteral("logo_position")).toString(QStringLiteral("top-right"));
            const QPointF at = LegacyPosition(position);
            item.x = at.x();
            item.y = at.y();
            item.anchor = CleanAnchor(position);
            item.scale = std::clamp(backdrop.value(QStringLiteral("logo_size")).toInt(96), 16, 1024) / 128.0;
            item.opacity = std::clamp(backdrop.value(QStringLiteral("logo_opacity")).toInt(85), 0, 100) / 100.0;
            look.items.append(item);
        }
        const QString text = backdrop.value(QStringLiteral("text")).toString().left(200);
        if (!text.trimmed().isEmpty()) {
            LookItem item;
            item.kind = LookItem::Kind::Text;
            item.text = text;
            item.color = ReadColor(backdrop, "text_color", item.color);
            item.font_size = std::clamp(backdrop.value(QStringLiteral("text_size")).toInt(28), 6, 200);
            const QString position = backdrop.value(QStringLiteral("text_position")).toString(QStringLiteral("bottom-right"));
            const QPointF at = LegacyPosition(position);
            item.x = at.x();
            item.y = at.y();
            item.anchor = CleanAnchor(position);
            item.z = 1;
            look.items.append(item);
        }
    }
    const QJsonObject elements = o.value(QStringLiteral("elements")).toObject();
    for (auto it = elements.begin(); it != elements.end(); ++it) {
        if (FindElementPart(it.key()) == nullptr) {
            continue; // only the known parts
        }
        const ElementStyle e = ElementFromJson(it.value().toObject());
        if (!e.IsEmpty()) {
            look.elements.insert(it.key(), e);
        }
    }
    look.extra_qss = o.value(QStringLiteral("extra_style")).toString().left(64 * 1024);
    look.file_name = QFileInfo(path).fileName();
    return look;
}

bool WriteLookFile(const Look& look, const QString& path, QString* error) {
    QJsonObject colors{{QStringLiteral("background"), ColorName(look.background)},
                       {QStringLiteral("panel"), ColorName(look.panel)},
                       {QStringLiteral("text"), ColorName(look.text)},
                       {QStringLiteral("accent"), ColorName(look.accent)},
                       {QStringLiteral("glow"), ColorName(look.glow)}};
    QJsonObject ribbons{{QStringLiteral("enabled"), look.ribbons},
                        {QStringLiteral("top"), look.ribbon_top},
                        {QStringLiteral("bottom"), look.ribbon_bottom},
                        {QStringLiteral("speed"), look.ribbon_speed},
                        {QStringLiteral("color"), ColorName(look.ribbon_color)},
                        {QStringLiteral("top_messages"), QJsonArray::fromStringList(look.top_messages)},
                        {QStringLiteral("bottom_messages"), QJsonArray::fromStringList(look.bottom_messages)},
                        {QStringLiteral("secret_messages"), look.secret_messages}};
    QJsonObject font{{QStringLiteral("family"), look.font_family},
                     {QStringLiteral("size"), look.font_size}};
    QJsonArray items;
    for (const LookItem& item : look.items) {
        items.append(ItemToJson(item));
    }
    QJsonObject elements;
    for (auto it = look.elements.cbegin(); it != look.elements.cend(); ++it) {
        if (!it.value().IsEmpty()) {
            elements.insert(it.key(), ElementToJson(it.value()));
        }
    }
    QJsonObject o{{QStringLiteral("format"), QStringLiteral("construct-look")},
                  {QStringLiteral("version"), 2},
                  {QStringLiteral("items"), items},
                  {QStringLiteral("elements"), elements},
                  {QStringLiteral("name"), look.name},
                  {QStringLiteral("author"), look.author},
                  {QStringLiteral("base"), look.base},
                  {QStringLiteral("colors"), colors},
                  {QStringLiteral("ribbons"), ribbons},
                  {QStringLiteral("font"), font},
                  {QStringLiteral("corner_radius"), look.corner_radius},
                  {QStringLiteral("backdrop"),
                   QJsonObject{{QStringLiteral("image"), QString::fromLatin1(look.bg_image.toBase64())},
                               {QStringLiteral("fit"), look.bg_fit},
                               {QStringLiteral("opacity"), look.bg_opacity}}},
                  {QStringLiteral("extra_style"), look.extra_qss}};
    QSaveFile f(path);
    if (!f.open(QFile::WriteOnly) || f.write(QJsonDocument(o).toJson(QJsonDocument::Indented)) < 0 ||
        !f.commit()) {
        if (error) {
            *error = f.errorString();
        }
        return false;
    }
    return true;
}

bool SaveLook(Look& look, QString* error) {
    if (look.file_name.isEmpty()) {
        look.file_name = SafeFileName(look.name);
    }
    return WriteLookFile(look, LooksDir() + QLatin1Char('/') + look.file_name, error);
}

bool IsLookTheme(const QString& theme) {
    return theme.startsWith(QLatin1String(ThemePrefix));
}

QString ThemeValueFor(const Look& look) {
    return QString::fromLatin1(ThemePrefix) + look.file_name;
}

std::optional<Look> LookForTheme(const QString& theme) {
    if (!IsLookTheme(theme)) {
        return std::nullopt;
    }
    const QString file = theme.mid(int(std::char_traits<char>::length(ThemePrefix)));
    if (file.contains(QLatin1Char('/')) || file.contains(QLatin1Char('\\'))) {
        return std::nullopt; // only files inside the looks folder
    }
    return LoadLook(LooksDir() + QLatin1Char('/') + file);
}

QString BaseThemeFor(const QString& theme) {
    if (const auto look = LookForTheme(theme)) {
        return look->base;
    }
    return IsLookTheme(theme) ? QStringLiteral("construct") : theme;
}

QString StyleSheetFor(const QString& theme) {
    if (const auto look = LookForTheme(theme)) {
        return StyleSheetForLook(*look);
    }
    return ReadResource(QStringLiteral(":%1/style.qss").arg(BaseThemeFor(theme)));
}

bool ElementStyle::IsEmpty() const {
    return *this == ElementStyle{};
}

const QList<ElementPart>& ElementParts() {
    // key (selector), label, box selectors, text selectors, rule that collapses the part
    static const QList<ElementPart> parts{
        {"QMenuBar", QT_TRANSLATE_NOOP("ConstructLooks", "Menu bar"), "QMenuBar", "QMenuBar::item", ""},
        {"QStatusBar", QT_TRANSLATE_NOOP("ConstructLooks", "Status bar"), "QStatusBar",
         "QStatusBar QLabel",
         "QStatusBar { min-height: 0px; max-height: 0px; padding: 0px; margin: 0px; border: none; }"},
        {"QStatusBar QPushButton", QT_TRANSLATE_NOOP("ConstructLooks", "Status bar buttons"),
         "QStatusBar QPushButton, QStatusBar QPushButton#TogglableStatusBarButton, "
         "QStatusBar QPushButton#RendererStatusBarButton, QStatusBar QPushButton#GPUStatusBarButton, "
         "QStatusBar QPushButton#DockingStatusBarButton, QStatusBar QPushButton#RefreshButton",
         "",
         "QStatusBar QPushButton { min-width: 0px; max-width: 0px; padding: 0px; margin: 0px; border: none; }"},
        {"GameList QAbstractItemView", QT_TRANSLATE_NOOP("ConstructLooks", "Game list"),
         "GameList QAbstractItemView", "", ""},
        {"GameList QHeaderView::section", QT_TRANSLATE_NOOP("ConstructLooks", "Game list header"),
         "GameList QHeaderView::section", "",
         "GameList QHeaderView { min-height: 0px; max-height: 0px; }"},
        {"GameListSearchField", QT_TRANSLATE_NOOP("ConstructLooks", "Filter bar"), "GameListSearchField",
         "GameListSearchField QLabel, GameListSearchField QLineEdit",
         "GameListSearchField { min-height: 0px; max-height: 0px; }"},
    };
    return parts;
}

const ElementPart* FindElementPart(const QString& key) {
    for (const ElementPart& part : ElementParts()) {
        if (key == QLatin1String(part.key)) {
            return &part;
        }
    }
    return nullptr;
}

QString ElementStyleSheet(const Look& look) {
    QString out;
    for (auto it = look.elements.cbegin(); it != look.elements.cend(); ++it) {
        const ElementPart* part = FindElementPart(it.key());
        const ElementStyle& e = it.value();
        if (part == nullptr || e.IsEmpty()) {
            continue;
        }
        QString text_rules;
        if (e.text.isValid()) {
            text_rules += QStringLiteral(" color: %1;").arg(ColorName(e.text));
        }
        if (!e.font_family.isEmpty()) {
            text_rules += QStringLiteral(" font-family: \"%1\";").arg(CleanFamily(e.font_family));
        }
        if (e.font_size > 0) {
            text_rules += QStringLiteral(" font-size: %1pt;").arg(e.font_size);
        }
        if (e.bold >= 0) {
            text_rules += e.bold == 1 ? QStringLiteral(" font-weight: bold;") : QStringLiteral(" font-weight: normal;");
        }
        QString box = text_rules;
        if (e.background.isValid()) {
            box += QStringLiteral(" background-color: %1;").arg(ColorName(e.background));
        }
        if (e.border_width >= 0 || e.border.isValid()) {
            const int width = e.border_width >= 0 ? e.border_width : 1;
            const QColor color = e.border.isValid() ? e.border : (e.text.isValid() ? e.text : look.panel);
            box += QStringLiteral(" border: %1px solid %2;").arg(width).arg(ColorName(color));
        }
        if (e.corner_radius >= 0) {
            box += QStringLiteral(" border-radius: %1px;").arg(e.corner_radius);
        }
        if (e.padding >= 0) {
            box += QStringLiteral(" padding: %1px;").arg(e.padding);
        }
        if (!box.isEmpty()) {
            out += QString::fromLatin1(part->selectors) +QStringLiteral(" {") + box + QStringLiteral(" }\n");
        }
        if (!text_rules.isEmpty() && part->text_selectors[0] != '\0') {
            out += QString::fromLatin1(part->text_selectors) + QStringLiteral(" {") + text_rules + QStringLiteral(" }\n");
        }
        if (e.hidden && part->hide_rule[0] != '\0') {
            out += QString::fromLatin1(part->hide_rule) + QLatin1Char('\n');
        }
    }
    return out;
}

QString StyleSheetForLook(const Look& look_value) {
    const Look* const look = &look_value;
    const QString base = look->base;
    QString qss = ReadResource(QStringLiteral(":%1/style.qss").arg(base));
    {
        if (base == QStringLiteral("construct")) {
            qss = RecolorStyleSheet(qss, *look);
        }
        // generated rules for the font and corner options
        QString generated;
        if (!look->font_family.isEmpty() || look->font_size > 0) {
            generated += QStringLiteral("QWidget {");
            if (!look->font_family.isEmpty()) {
                QString family = look->font_family;
                family.remove(QLatin1Char('"')).remove(QLatin1Char(';')).remove(QLatin1Char('}'));
                generated += QStringLiteral(" font-family: \"%1\";").arg(family);
            }
            if (look->font_size > 0) {
                generated += QStringLiteral(" font-size: %1pt;").arg(look->font_size);
            }
            generated += QStringLiteral(" }\n");
        }
        if (look->corner_radius >= 0) {
            generated += QStringLiteral("QPushButton, QToolButton, QLineEdit, QComboBox, QSpinBox, "
                                        "QDoubleSpinBox, QPlainTextEdit, QTextEdit, QProgressBar "
                                        "{ border-radius: %1px; }\n")
                             .arg(look->corner_radius);
        }
        if (!generated.isEmpty()) {
            qss += QStringLiteral("\n/* look options */\n") + generated;
        }
        const QString elements = ElementStyleSheet(*look);
        if (!elements.isEmpty()) {
            qss += QStringLiteral("\n/* look parts */\n") + elements;
        }
        if (!look->extra_qss.isEmpty()) {
            qss += QStringLiteral("\n/* look: %1 */\n").arg(look->name) + look->extra_qss + QLatin1Char('\n');
        }
    }
    return qss;
}

namespace {
void ApplyRibbons(const Look& look) {
    GlyphRibbon::Style style;
    style.top = look.ribbons && look.ribbon_top;
    style.bottom = look.ribbons && look.ribbon_bottom;
    style.speed = look.ribbon_speed;
    style.color = look.ribbon_color;
    style.top_messages = look.top_messages;
    style.bottom_messages = look.bottom_messages;
    style.secret_messages = look.secret_messages;
    GlyphRibbon::SetStyle(style);
}
} // namespace

void ApplyRibbonStyle(const QString& theme) {
    const auto found = LookForTheme(theme);
    ApplyRibbons(found.value_or(Look{}));
    // the game list background follows the same look (nothing for a plain theme)
    ConstructBackdrop::Instance().Apply(found ? &*found : nullptr);
}

void ApplyLookStyle(const Look& look) {
    qApp->setStyleSheet(StyleSheetForLook(look));
    ApplyRibbons(look);
}

void ApplyLookLive(const Look& look) {
    ApplyLookStyle(look);
    ConstructBackdrop::Instance().Apply(&look);
}

void RequestEditMode(const QString& theme) {
    g_edit_request = theme;
}

QString TakeEditRequest() {
    return std::exchange(g_edit_request, QString{});
}

} // namespace ConstructLooks
