// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <QByteArray>
#include <QColor>
#include <QList>
#include <QMap>
#include <QStringList>
#include <QString>

// Construct "looks": shareable files (*.constructlook, JSON) that describe a custom main-window
// look: which built-in theme it builds on, its five main colours (recolouring the Construct
// theme), the glyph ribbons (on/off, speed, colour) and optional extra Qt style sheet rules.
// They live in <data>/looks; the theme setting refers to one as "look:<file name>".
namespace ConstructLooks {

inline constexpr char ThemePrefix[] = "look:";
inline constexpr char FileSuffix[] = ".constructlook";
inline constexpr qsizetype MaxImageBytes = 15 * 1024 * 1024; // per picture inside a look

// Style for one part of the main window (menu bar, status bar, ...). Unset values keep the
// theme's own style.
struct ElementStyle {
    QColor background; // invalid = theme
    QColor text;
    QColor border;
    QString font_family; // empty = theme
    int font_size = 0;   // points; 0 = theme
    int bold = -1;       // -1 theme, 0 normal, 1 bold
    int border_width = -1;
    int corner_radius = -1;
    int padding = -1;
    bool hidden = false;

    bool IsEmpty() const;
    bool operator==(const ElementStyle&) const = default;
};

// A part of the main window that can be styled; `key` is its stable style sheet selector and the
// key in the look file's "elements".
struct ElementPart {
    const char* key;
    const char* label;
    const char* selectors;      // where the box properties go
    const char* text_selectors; // where text colour and font also go (may be empty)
    const char* hide_rule;      // style that collapses the part (empty = cannot hide)
};
const QList<ElementPart>& ElementParts();
const ElementPart* FindElementPart(const QString& key);

// A free object on the game list background: a text box or a picture (sticker, logo, GIF).
struct LookItem {
    enum class Kind { Text, Image };
    Kind kind = Kind::Text;
    QString text;
    QColor color{0xec, 0xe2, 0xc6};
    QString font_family; // empty = the game list's font
    int font_size = 28;  // points
    bool bold = true;
    bool shadow = true;
    QByteArray image;     // picture bytes (png/jpg/gif...), kept inside the look file
    double x = 0.5;       // centre, as a fraction of the game list width
    double y = 0.5;       // and height
    double rotation = 0;  // degrees, clockwise
    double scale = 1.0;   // pictures: 1 = fits a 128 px box; text: multiplies the font size
    double opacity = 1.0; // 0-1
    int z = 0;            // drawn from low to high
    // Older looks placed their text and logo against an edge ("top-right"); such an item keeps
    // that edge until it is moved. Empty = placed by x/y.
    QString anchor;
    bool operator==(const LookItem&) const = default;
};

struct Look {
    QString name = QStringLiteral("My look");
    QString author;
    QString base = QStringLiteral("construct"); // a built-in theme id
    // Construct theme colour roles; used when base is "construct".
    QColor background{0x11, 0x1a, 0x1c};
    QColor panel{0x3d, 0x57, 0x53};
    QColor text{0xec, 0xe2, 0xc6};
    QColor accent{0xc9, 0xa1, 0x4a};
    QColor glow{0x46, 0xe3, 0xbf};
    bool ribbons = true;        // master switch for the glyph ribbons
    bool ribbon_top = true;     // the one in the menu bar
    bool ribbon_bottom = true;  // the one in the status bar
    double ribbon_speed = 26.0; // pixels per second
    QColor ribbon_color{92, 232, 176};
    // Own messages for each ribbon (letters and spaces; empty = Construct's own messages).
    QStringList top_messages;
    QStringList bottom_messages;
    bool secret_messages = true; // the rare gold hidden lines
    QString font_family;         // empty = the theme's font
    int font_size = 0;           // points; 0 = the theme's size
    int corner_radius = -1;      // pixels for buttons, boxes and fields; -1 = the theme's
    // Game list background: a picture or an animated GIF (stored inside the look file).
    QByteArray bg_image;
    QString bg_fit = QStringLiteral("cover"); // cover, contain, center, tile, stretch
    int bg_opacity = 35;                       // 0-100
    // Text boxes and stickers on the game list (older looks' "text" and "logo" load as items).
    QList<LookItem> items;
    // Per-part styles, by ElementPart key.
    QMap<QString, ElementStyle> elements;
    QString extra_qss;
    QString file_name; // set when loaded or saved
};

// The looks folder; on first use it is filled with the built-in preset looks (once: a preset
// the user deletes stays deleted).
QString LooksDir();
// The file name a look with this name is saved under (unsafe characters replaced).
QString FileNameFor(const QString& name);
QList<Look> ListLooks();
std::optional<Look> LoadLook(const QString& path);
// Writes the look into the looks folder (file name from its name unless it already has one).
bool SaveLook(Look& look, QString* error = nullptr);
bool WriteLookFile(const Look& look, const QString& path, QString* error = nullptr);

bool IsLookTheme(const QString& theme);
QString ThemeValueFor(const Look& look);
// The look a theme value refers to, if it is a look that can be loaded.
std::optional<Look> LookForTheme(const QString& theme);

// The built-in theme a theme value finally uses (a look's base, or the value itself).
QString BaseThemeFor(const QString& theme);
// The base theme's style sheet with the look's colours and extra rules applied.
QString StyleSheetFor(const QString& theme);
// The same for a look held in memory (live preview while editing).
QString StyleSheetForLook(const Look& look);
// Style sheet rules for the look's per-part styles only.
QString ElementStyleSheet(const Look& look);
// Applies the look's ribbon options (or the defaults for a plain theme) to the glyph ribbons.
void ApplyRibbonStyle(const QString& theme);
// Applies a look held in memory: app style sheet, ribbons and game list background.
void ApplyLookLive(const Look& look);
// Only the app style sheet and the ribbons (the background stays as it is).
void ApplyLookStyle(const Look& look);

// The Customize editor can ask for the on-window editor; it starts once the settings close.
void RequestEditMode(const QString& theme);
QString TakeEditRequest();

} // namespace ConstructLooks
