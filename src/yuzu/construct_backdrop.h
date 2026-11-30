// SPDX-FileCopyrightText: 2026 birdman311
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include <QBuffer>
#include <QHash>
#include <QImage>
#include <QList>
#include <QMovie>
#include <QObject>
#include <QPointer>
#include <QTransform>

#include "yuzu/construct_looks.h"

class QWidget;

// Draws a look's game list background (picture or animated GIF) and its items (text boxes and
// stickers, each moved, turned and scaled) under the game list rows. The rows, selection and
// scrolling work as before on top of it.
class ConstructBackdrop : public QObject {
public:
    static ConstructBackdrop& Instance();

    // The widget whose item views get the backdrop (the game list).
    void SetGameList(QWidget* game_list);
    QWidget* GameListWidget() const {
        return root.data();
    }
    // Uses `look` (or nothing for a plain theme) on every item view inside the game list.
    void Apply(const ConstructLooks::Look* look);
    // Replaces only the items (fast; pictures already decoded are kept). Used while editing.
    void SetItems(const QList<ConstructLooks::LookItem>& items);
    // Keeps drawing even with nothing to show (so new items appear while editing).
    void SetEditing(bool editing);

    // The game list view currently shown (its viewport), or nullptr.
    QWidget* CurrentViewport() const;
    // An item's box around its own centre, before its transform.
    QRectF ItemBox(int index, const QWidget* viewport) const;
    // Maps an item's box into viewport coordinates.
    QTransform ItemTransform(int index, const QWidget* viewport) const;
    // The top-most item under `pos` (viewport coordinates), or -1.
    int ItemAt(const QPointF& pos, const QWidget* viewport) const;
    // Item indices in drawing order (low z first).
    QList<int> DrawOrder() const;

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    struct Sprite {
        QImage still;
        std::unique_ptr<QBuffer> buffer;
        std::unique_ptr<QMovie> movie;
        QImage Frame() const {
            return movie ? movie->currentImage() : still;
        }
    };

    ConstructBackdrop() = default;
    void Paint(QWidget* viewport);
    void Repaint();
    void Install();
    void Uninstall();
    QFont ItemFont(const ConstructLooks::LookItem& item, const QWidget* viewport) const;
    std::shared_ptr<Sprite> SpriteFor(const QByteArray& bytes);

    QPointer<QWidget> root;
    ConstructLooks::Look look;
    bool has_look = false;
    bool editing = false;
    QImage still;
    std::unique_ptr<QBuffer> movie_data;
    std::unique_ptr<QMovie> movie;
    QList<std::shared_ptr<Sprite>> sprites; // one per item (null for text)
    QHash<QByteArray, std::shared_ptr<Sprite>> sprite_cache;
    QList<QPointer<QWidget>> viewports;
};
